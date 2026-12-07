import { useEffect, useRef, useState } from 'react'
import { Play, Square, Trash2, Wand2 } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type Example = { prompt: string; completion: string }
type Sample = { prompt: string; expected: string; output: string; correct: boolean }
type EvalRes = { accuracy: number; samples: Sample[] }
type Job = {
  id: string; name: string; base_model: string; status: string; phase: string; step: number; total_steps: number
  losses: { step: number; epoch: number; loss: number }[]; baseline: EvalRes | null; result: EvalRes | null
  trainable_params: number; total_params: number; train_tokens: number; openai_cost_estimate: number; error: string | null; elapsed_s: number
}
type Adapter = { name: string; base_model: string; baseline_accuracy: number; accuracy: number; final_loss: number | null; train_examples: number }
type BaseModel = { id: string; description: string }
type CompareRes = { fine_tuned: string; base: string; latency_ms: { fine_tuned: number; base: number } }

const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : `${n}`)

function parseJsonl(text: string): Example[] {
  return text.split('\n').filter((l) => l.trim()).map((l, i) => {
    let row: Partial<Example>
    try { row = JSON.parse(l) } catch { throw new Error(`Line ${i + 1} is not valid JSON`) }
    if (!row.prompt || !row.completion) throw new Error(`Line ${i + 1} needs "prompt" and "completion"`)
    return { prompt: String(row.prompt), completion: String(row.completion) }
  })
}

function Hyper({ label, hint, children }: { label: string; hint: string; children: React.ReactNode }) {
  return <label className="block text-sm"><span className="label" title={hint}>{label}</span>{children}</label>
}

function EvalTable({ before, after }: { before: EvalRes; after: EvalRes | null }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-slate-400"><tr><th className="py-1">Held-out ticket</th><th>Expected</th><th>Base model</th><th>Fine-tuned</th></tr></thead>
        <tbody>
          {before.samples.map((s, i) => {
            const a = after?.samples[i]
            return (
              <tr key={i} className="border-t border-slate-800 align-top">
                <td className="py-1.5 pr-2">{s.prompt.split('\n').pop()}</td>
                <td className="pr-2 font-mono">{s.expected}</td>
                <td className={`pr-2 font-mono ${s.correct ? 'text-emerald-300' : 'text-red-300'}`}>{s.output.slice(0, 90)}{s.output.length > 90 && '…'}</td>
                <td className={`font-mono ${a?.correct ? 'text-emerald-300' : 'text-red-300'}`}>{a ? a.output.slice(0, 90) : '…'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export default function FineTuning() {
  const [models, setModels] = useState<BaseModel[]>([])
  const [sample, setSample] = useState<Example[]>([])
  const [adapters, setAdapters] = useState<Adapter[]>([])
  const [name, setName] = useState('tickets-json')
  const [base, setBase] = useState('HuggingFaceTB/SmolLM2-135M-Instruct')
  const [useCustom, setUseCustom] = useState(false)
  const [custom, setCustom] = useState('')
  const [hp, setHp] = useState({ rank: 8, alpha: 16, learning_rate: 0.001, epochs: 5, batch_size: 8 })
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [adapter, setAdapter] = useState('')
  const [prompt, setPrompt] = useState('')
  const [cmp, setCmp] = useState<CompareRes | null>(null)
  const [comparing, setComparing] = useState(false)
  const timer = useRef<number | undefined>(undefined)

  const loadAdapters = () => api.get<{ adapters: Adapter[] }>('/finetune/adapters').then((r) => setAdapters(r.adapters))
  useEffect(() => {
    api.get<{ models: BaseModel[] }>('/finetune/base-models').then((r) => setModels(r.models)).catch((e) => setError(e.message))
    api.get<{ examples: Example[] }>('/finetune/sample-dataset').then((r) => {
      setSample(r.examples)
      setPrompt(r.examples[0].prompt.split('\n')[0] + '\nTicket: The app crashes every time I upload a photo')
    }).catch(() => undefined)
    loadAdapters().catch(() => undefined)
    return () => window.clearInterval(timer.current)
  }, [])

  const poll = (id: string) => {
    window.clearInterval(timer.current)
    timer.current = window.setInterval(async () => {
      try {
        const j = await api.get<Job>(`/finetune/jobs/${id}`)
        setJob(j)
        if (!['queued', 'running'].includes(j.status)) {
          window.clearInterval(timer.current)
          if (j.status === 'completed') { loadAdapters(); setAdapter(j.name) }
        }
      } catch (e) { setError((e as Error).message); window.clearInterval(timer.current) }
    }, 1500)
  }

  const train = async () => {
    setError(null); setJob(null)
    try {
      const examples = useCustom ? parseJsonl(custom) : undefined
      const j = await api.post<Job>('/finetune/jobs', { name, base_model: base, examples, ...hp })
      setJob(j); poll(j.id)
    } catch (e) { setError((e as Error).message) }
  }

  const runCompare = async () => {
    setComparing(true); setError(null); setCmp(null)
    try { setCmp(await api.post<CompareRes>('/finetune/compare', { adapter, prompt })) } catch (e) { setError((e as Error).message) } finally { setComparing(false) }
  }

  const running = job && ['queued', 'running'].includes(job.status)
  const num = (k: keyof typeof hp, step: number) => (
    <input type="number" step={step} className="input" value={hp[k]} onChange={(e) => setHp({ ...hp, [k]: Number(e.target.value) })} />
  )

  return (
    <div>
      <PageHeader title="Fine-tuning Lab" subtitle="Teach a small open-source model a new skill with LoRA, on CPU, in about a minute. LoRA freezes the pre-trained weights and trains small low-rank matrices added to the attention layers, so under 1% of the parameters change. The sample task turns support tickets into strict JSON, which the base model can't do reliably. Accuracy is measured on held-out tickets before and after training."
        concepts={['Fine-tuning', 'LoRA / PEFT', 'Supervised fine-tuning', 'Loss curve', 'Hyperparameters', 'Held-out evaluation', 'Hugging Face', 'Training cost']} />
      <ErrorBox error={error} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-3">
          <h2 className="font-medium">1. Data and hyperparameters</h2>
          <Hyper label="Adapter name" hint="Saved under data/adapters/<name>"><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></Hyper>
          <Hyper label="Base model" hint="Pre-trained instruct model from Hugging Face">
            <select className="input" value={base} onChange={(e) => setBase(e.target.value)}>{models.map((m) => <option key={m.id} value={m.id}>{m.id}: {m.description}</option>)}</select>
          </Hyper>
          <div className="flex gap-3 text-sm">
            <label className="flex items-center gap-1.5"><input type="radio" checked={!useCustom} onChange={() => setUseCustom(false)} />Sample: {sample.length} support tickets to JSON</label>
            <label className="flex items-center gap-1.5"><input type="radio" checked={useCustom} onChange={() => setUseCustom(true)} />Your data (JSONL)</label>
          </div>
          {useCustom
            ? <textarea className="input h-32 font-mono text-xs" placeholder={'{"prompt": "Translate to French: cat", "completion": "chat"}\n{"prompt": "...", "completion": "..."}'} value={custom} onChange={(e) => setCustom(e.target.value)} />
            : <pre className="max-h-32 overflow-auto rounded-lg bg-slate-900 p-2 text-[11px] text-slate-300">{sample.slice(0, 3).map((e) => JSON.stringify(e)).join('\n')}</pre>}
          <div className="grid grid-cols-2 gap-2">
            <Hyper label="LoRA rank (r)" hint="Size of the low-rank matrices: more capacity, more parameters">{num('rank', 1)}</Hyper>
            <Hyper label="LoRA alpha" hint="Scaling factor; the update is scaled by alpha / r">{num('alpha', 1)}</Hyper>
            <Hyper label="Learning rate" hint="LoRA tolerates higher rates than full fine-tuning">{num('learning_rate', 0.0001)}</Hyper>
            <Hyper label="Epochs" hint="Passes over the training set">{num('epochs', 1)}</Hyper>
            <Hyper label="Batch size" hint="Examples per gradient step">{num('batch_size', 1)}</Hyper>
          </div>
          <div className="flex gap-2">
            <button className="btn" disabled={!!running || !name.trim()} onClick={train}><Play className="h-4 w-4" />Train</button>
            {running && <button className="btn-ghost" onClick={() => api.post(`/finetune/jobs/${job!.id}/cancel`)}><Square className="h-4 w-4" />Cancel</button>}
          </div>
        </div>

        <div className="card space-y-3 xl:col-span-2">
          <h2 className="font-medium">2. Training run</h2>
          {!job && <p className="text-sm text-slate-500">Start a run to see the loss curve and before/after evaluation.</p>}
          {job && (
            <>
              <div className="flex flex-wrap items-center gap-3 text-sm">
                {running ? <Spinner label={job.phase} /> : <span className={job.status === 'completed' ? 'text-emerald-300' : 'text-red-300'}>{job.phase}{job.error && `: ${job.error}`}</span>}
                <span className="text-slate-400">step {job.step}/{job.total_steps || '?'} · {job.elapsed_s}s</span>
              </div>
              <div className="h-1.5 rounded bg-slate-800"><div className="h-1.5 rounded bg-indigo-500 transition-all" style={{ width: `${job.total_steps ? (job.step / job.total_steps) * 100 : 0}%` }} /></div>
              <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
                <Stat label="Trainable params" value={job.total_params ? `${fmt(job.trainable_params)} (${((job.trainable_params / job.total_params) * 100).toFixed(2)}%)` : '–'} />
                <Stat label="Training tokens" value={job.train_tokens ? fmt(job.train_tokens) : '–'} />
                <Stat label="Accuracy before → after" value={job.baseline ? `${(job.baseline.accuracy * 100).toFixed(0)}% → ${job.result ? `${(job.result.accuracy * 100).toFixed(0)}%` : '…'}` : '–'} />
                <Stat label="Same run on OpenAI" value={job.train_tokens ? `$${job.openai_cost_estimate.toFixed(4)}` : '–'} />
              </div>
              {job.losses.length > 0 && (
                <div className="h-56">
                  <ResponsiveContainer>
                    <LineChart data={job.losses}>
                      <CartesianGrid stroke="#1e293b" />
                      <XAxis dataKey="step" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                      <Line type="monotone" dataKey="loss" stroke="#818cf8" dot={false} strokeWidth={2} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
              {job.baseline && <EvalTable before={job.baseline} after={job.result} />}
            </>
          )}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-3 xl:col-span-2">
          <h2 className="flex items-center gap-2 font-medium"><Wand2 className="h-4 w-4 text-indigo-300" />3. Base vs fine-tuned</h2>
          <select className="input" value={adapter} onChange={(e) => setAdapter(e.target.value)}>
            <option value="">Pick an adapter</option>
            {adapters.map((a) => <option key={a.name} value={a.name}>{a.name} ({a.base_model.split('/')[1]})</option>)}
          </select>
          <textarea className="input h-20" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          <button className="btn" disabled={!adapter || !prompt.trim() || comparing} onClick={runCompare}>Compare</button>
          {comparing && <Spinner label="Generating with and without the adapter…" />}
          {cmp && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div><div className="label">Base model · {cmp.latency_ms.base} ms</div><pre className="whitespace-pre-wrap rounded-lg bg-slate-900 p-2 text-xs">{cmp.base}</pre></div>
              <div><div className="label">Fine-tuned (LoRA on) · {cmp.latency_ms.fine_tuned} ms</div><pre className="whitespace-pre-wrap rounded-lg bg-slate-900 p-2 text-xs text-emerald-200">{cmp.fine_tuned}</pre></div>
            </div>
          )}
        </div>
        <div className="card space-y-2">
          <h2 className="font-medium">Saved adapters</h2>
          {adapters.length === 0 && <p className="text-sm text-slate-500">None yet.</p>}
          {adapters.map((a) => (
            <div key={a.name} className="flex items-center justify-between rounded-lg border border-slate-800 p-2 text-sm">
              <div><div>{a.name}</div><div className="text-xs text-slate-400">{a.train_examples} examples · accuracy {(a.baseline_accuracy * 100).toFixed(0)}% → {(a.accuracy * 100).toFixed(0)}%</div></div>
              <button className="btn-ghost" title="Delete" onClick={() => api.del(`/finetune/adapters/${a.name}`).then(loadAdapters)}><Trash2 className="h-4 w-4" /></button>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
