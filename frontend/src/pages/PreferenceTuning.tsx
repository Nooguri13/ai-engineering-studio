import { useEffect, useRef, useState } from 'react'
import { Play, Square, Wand2 } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type Pair = { prompt: string; chosen: string; rejected: string }
type Sample = { prompt: string; chosen: string; output: string; words: number; concise: boolean; has_answer: boolean }
type EvalRes = {
  preference_accuracy: number; chosen_logp: number; rejected_logp: number; avg_words: number; concise_rate: number; answer_rate: number
  reward_accuracy?: number; mean_margin?: number; samples: Sample[]
}
type Step = { step: number; epoch: number; loss: number; reward_accuracy: number; margin: number }
type Job = {
  id: string; name: string; status: string; phase: string; step: number; total_steps: number; losses: Step[]
  baseline: EvalRes | null; result: EvalRes | null; trainable_params: number; total_params: number
  train_tokens: number; openai_cost_estimate: number; error: string | null; elapsed_s: number
  params: { method?: string }; started: number
}
type CompareRes = { fine_tuned: string; base: string; latency_ms: { fine_tuned: number; base: number } }

const pct = (x: number) => `${(x * 100).toFixed(0)}%`

function parsePairs(text: string): Pair[] {
  return text.split('\n').filter((l) => l.trim()).map((l, i) => {
    let row: Partial<Pair>
    try { row = JSON.parse(l) } catch { throw new Error(`Line ${i + 1} is not valid JSON`) }
    if (!row.prompt || !row.chosen || !row.rejected) throw new Error(`Line ${i + 1} needs "prompt", "chosen" and "rejected"`)
    return { prompt: String(row.prompt), chosen: String(row.chosen), rejected: String(row.rejected) }
  })
}

function BeforeAfter({ label, before, after, hint }: { label: string; before: string; after?: string; hint: string }) {
  return <div title={hint}><Stat label={label} value={`${before} → ${after ?? '…'}`} /></div>
}

export default function PreferenceTuning() {
  const [pairs, setPairs] = useState<Pair[]>([])
  const [about, setAbout] = useState('')
  const [losses, setLosses] = useState<Record<string, string>>({})
  const [useCustom, setUseCustom] = useState(false)
  const [custom, setCustom] = useState('')
  const [name, setName] = useState('concise-dpo')
  const [hp, setHp] = useState({ loss: 'dpo', beta: 0.1, learning_rate: 0.0005, epochs: 3, batch_size: 4, rank: 8, alpha: 16 })
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [prompt, setPrompt] = useState('What is the capital of Japan?')
  const [cmp, setCmp] = useState<CompareRes | null>(null)
  const [comparing, setComparing] = useState(false)
  const [adapterGone, setAdapterGone] = useState(false)
  const timer = useRef<number | undefined>(undefined)

  const poll = (id: string) => {
    window.clearInterval(timer.current)
    timer.current = window.setInterval(async () => {
      try {
        const j = await api.get<Job>(`/finetune/jobs/${id}`)
        setJob(j)
        if (!['queued', 'running'].includes(j.status)) window.clearInterval(timer.current)
      } catch (e) { setError((e as Error).message); window.clearInterval(timer.current) }
    }, 1500)
  }

  useEffect(() => {
    api.get<{ description: string; pairs: Pair[]; losses: Record<string, string> }>('/finetune/preference/sample-dataset')
      .then((r) => { setPairs(r.pairs); setAbout(r.description); setLosses(r.losses) }).catch((e) => setError(e.message))
    api.get<{ jobs: Job[] }>('/finetune/jobs').then((r) => {
      const last = r.jobs.filter((j) => j.params?.method === 'preference').sort((x, y) => y.started - x.started)[0]
      if (!last) return
      setJob(last)
      if (['queued', 'running'].includes(last.status)) poll(last.id)
      // the adapter may have been deleted (or replaced by a newer one with the same name) since this run
      else if (last.status === 'completed') api.get<{ adapters: { name: string; created: number }[] }>('/finetune/adapters')
        .then((a) => setAdapterGone(!a.adapters.some((x) => x.name === last.name && x.created >= last.started && x.created <= last.started + last.elapsed_s + 5)))
        .catch(() => {})
    }).catch(() => {})
    return () => window.clearInterval(timer.current)
  }, [])

  const train = async () => {
    setError(null); setCmp(null)
    try {
      const custom_pairs = useCustom ? parsePairs(custom) : undefined
      const j = await api.post<Job>('/finetune/preference/jobs', { name, pairs: custom_pairs, ...hp })
      setJob(j); setAdapterGone(false); poll(j.id)
    } catch (e) { setError((e as Error).message) }
  }

  const compare = async () => {
    if (!job) return
    setComparing(true); setError(null); setCmp(null)
    try { setCmp(await api.post<CompareRes>('/finetune/compare', { adapter: job.name, prompt, max_new_tokens: 64 })) } catch (e) { setError((e as Error).message) } finally { setComparing(false) }
  }

  const running = !!job && ['queued', 'running'].includes(job.status)
  const num = (k: 'beta' | 'learning_rate' | 'epochs' | 'batch_size' | 'rank' | 'alpha', step: number, hint: string, label: string) => (
    <label className="block text-sm"><span className="label" title={hint}>{label}</span>
      <input type="number" step={step} className="input" value={hp[k]} onChange={(e) => setHp({ ...hp, [k]: Number(e.target.value) })} /></label>
  )
  const b = job?.baseline, a = job?.result

  return (
    <div>
      <PageHeader title="Preference Tuning (DPO)" subtitle="Align a small model with human preferences instead of copying answers. Each training example is a prompt with a preferred and a rejected answer. Direct Preference Optimization (DPO) raises the preferred answer's probability relative to the rejected one, measured against the frozen original model, which keeps the tuned model close to it. Classic RLHF needs a separate reward model and PPO; DPO gets the same objective from one classification-style loss. The sample teaches SmolLM2-135M to answer in a few words: each rejected answer is the model's own long reply, so training moves it away from its own habit."
        concepts={['RLHF', 'DPO', 'IPO', 'Reward model', 'Reference model / KL', 'Preference data', 'Alignment', 'LoRA']} />
      <ErrorBox error={error} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-3">
          <h2 className="font-medium">1. Preference data and settings</h2>
          <label className="block text-sm"><span className="label">Adapter name</span><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></label>
          <div className="flex gap-3 text-sm">
            <label className="flex items-center gap-1.5"><input type="radio" checked={!useCustom} onChange={() => setUseCustom(false)} />Sample: {pairs.length} pairs</label>
            <label className="flex items-center gap-1.5"><input type="radio" checked={useCustom} onChange={() => setUseCustom(true)} />Your pairs (JSONL)</label>
          </div>
          {useCustom
            ? <textarea className="input h-32 font-mono text-xs" placeholder={'{"prompt": "...", "chosen": "preferred answer", "rejected": "worse answer"}'} value={custom} onChange={(e) => setCustom(e.target.value)} />
            : (
              <div className="space-y-2">
                <p className="text-xs text-slate-400">{about}</p>
                {pairs.slice(0, 2).map((p) => (
                  <div key={p.prompt} className="rounded-lg bg-slate-900 p-2 text-xs">
                    <div className="text-slate-300">{p.prompt}</div>
                    <div className="text-emerald-300">✓ {p.chosen}</div>
                    <div className="text-red-300">✗ {p.rejected}</div>
                  </div>
                ))}
              </div>
            )}
          <label className="block text-sm"><span className="label">Loss</span>
            <select className="input" value={hp.loss} onChange={(e) => setHp({ ...hp, loss: e.target.value })}>
              {Object.entries(losses).map(([k, v]) => <option key={k} value={k}>{k.toUpperCase()}: {v}</option>)}
            </select></label>
          <div className="grid grid-cols-2 gap-2">
            {num('beta', 0.05, 'How strongly the tuned model is tied to the original. Lower β allows bigger changes.', 'β (KL strength)')}
            {num('learning_rate', 0.0001, 'Optimizer step size', 'Learning rate')}
            {num('epochs', 1, 'Passes over the training pairs', 'Epochs')}
            {num('batch_size', 1, 'Pairs per gradient step', 'Batch size (pairs)')}
            {num('rank', 1, 'LoRA rank', 'LoRA rank')}
            {num('alpha', 1, 'LoRA alpha', 'LoRA alpha')}
          </div>
          <div className="flex gap-2">
            <button className="btn" disabled={running || !name.trim()} onClick={train}><Play className="h-4 w-4" />Train</button>
            {running && <button className="btn-ghost" onClick={() => api.post(`/finetune/jobs/${job!.id}/cancel`)}><Square className="h-4 w-4" />Cancel</button>}
          </div>
        </div>

        <div className="card space-y-3 xl:col-span-2">
          <h2 className="font-medium">2. Training run</h2>
          {!job && <p className="text-sm text-slate-500">Train to see the loss, the reward margin and a before/after comparison on held-out prompts. Takes about 2 minutes on CPU.</p>}
          {job && (
            <>
              <div className="flex flex-wrap items-center gap-3 text-sm">
                {running ? <Spinner label={job.phase} /> : <span className={job.status === 'completed' ? 'text-emerald-300' : 'text-red-300'}>{job.phase}{job.error && `: ${job.error}`}</span>}
                <span className="text-slate-400">step {job.step}/{job.total_steps || '?'} · {job.elapsed_s}s</span>
              </div>
              <div className="h-1.5 rounded bg-slate-800"><div className="h-1.5 rounded bg-indigo-500 transition-all" style={{ width: `${job.total_steps ? (job.step / job.total_steps) * 100 : 0}%` }} /></div>
              {b && (
                <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
                  <BeforeAfter label="Average words" before={`${b.avg_words}`} after={a ? `${a.avg_words}` : undefined} hint="Length of the answers to held-out prompts" />
                  <BeforeAfter label="Concise (≤ 15 words)" before={pct(b.concise_rate)} after={a ? pct(a.concise_rate) : undefined} hint="Share of held-out answers with at most 15 words" />
                  <BeforeAfter label="Contains the answer" before={pct(b.answer_rate)} after={a ? pct(a.answer_rate) : undefined} hint="Share of held-out answers that contain at least half the reference answer's key words. Shorter must not mean wrong." />
                  <Stat label="Reward accuracy · margin" value={a?.reward_accuracy !== undefined ? `${pct(a.reward_accuracy)} · ${a.mean_margin}` : '–'} />
                </div>
              )}
              {job.losses.length > 0 && (
                <div className="h-56">
                  <ResponsiveContainer>
                    <LineChart data={job.losses}>
                      <CartesianGrid stroke="#1e293b" />
                      <XAxis dataKey="step" stroke="#64748b" fontSize={11} />
                      <YAxis yAxisId="l" stroke="#64748b" fontSize={11} />
                      <YAxis yAxisId="m" orientation="right" stroke="#64748b" fontSize={11} />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                      <Legend />
                      <Line yAxisId="l" type="monotone" dataKey="loss" stroke="#818cf8" dot={false} strokeWidth={2} isAnimationActive={false} />
                      <Line yAxisId="m" type="monotone" dataKey="margin" name="reward margin (β·Δ log-ratio)" stroke="#34d399" dot={false} strokeWidth={2} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
              {b && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="text-slate-400"><tr><th className="py-1">Held-out prompt</th><th>Before</th><th>After</th></tr></thead>
                    <tbody>
                      {b.samples.map((s, i) => {
                        const t = a?.samples[i]
                        return (
                          <tr key={s.prompt} className="border-t border-slate-800 align-top">
                            <td className="py-1.5 pr-2">{s.prompt}</td>
                            <td className={`pr-2 ${s.concise ? '' : 'text-slate-400'}`}>{s.output}</td>
                            <td className={t?.concise ? 'text-emerald-300' : 'text-slate-400'}>{t ? t.output : '…'}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {job?.status === 'completed' && (
        <div className="card mt-4 space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Wand2 className="h-4 w-4 text-indigo-300" />3. Try your own prompt</h2>
          <textarea className="input h-16" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          {adapterGone && <p className="text-xs text-amber-300">This run's adapter was deleted or replaced, so it can't be compared. Train again to try prompts.</p>}
          <button className="btn" disabled={!prompt.trim() || comparing || adapterGone} onClick={compare}>Compare</button>
          {comparing && <Spinner label="Generating with and without the adapter…" />}
          {cmp && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div><div className="label">Original model</div><pre className="whitespace-pre-wrap rounded-lg bg-slate-900 p-2 text-xs">{cmp.base}</pre></div>
              <div><div className="label">Preference-tuned</div><pre className="whitespace-pre-wrap rounded-lg bg-slate-900 p-2 text-xs text-emerald-200">{cmp.fine_tuned}</pre></div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
