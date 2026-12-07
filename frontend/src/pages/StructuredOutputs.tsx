import { useEffect, useState } from 'react'
import { Braces, CheckCircle2, Play, Wrench, XCircle } from 'lucide-react'
import { api, fmtUSD, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Err = { path: string; message: string }
type Attempt = { raw: string; parsed: boolean; valid: boolean; value: unknown; repairs: string[]; errors: Err[]; notes?: string[]; latency_ms: number }
type RunRes = { strategy: string; value: unknown; valid: boolean; parsed: boolean; retries: number; attempts: Attempt[]; usage: Usage; accuracy?: { score: number; fields: Record<string, boolean> } }
type Step = { type: 'call' | 'result' | 'final' | 'note'; tool?: string; arguments?: unknown; valid?: boolean; errors?: Err[]; result?: unknown; text?: string }
type ToolScore = { tool_ok: boolean; args_ok: boolean; valid_calls: number; calls: number; answer_ok: boolean }
type ToolRes = { answer: string; trace: Step[]; usage: Usage; score?: ToolScore }
type Preset = { title: string; schema: object; input: string }
type Tool = { name: string; description: string; parameters: object }
type Presets = {
  schemas: Record<string, Preset>; tools: Tool[]; strategies: Record<string, string>
  eval: { extraction: { id: string; schema: string }[]; tools: { id: string; prompt: string; tool: string }[] }
}
type BenchRow = { strategy: string; n: number; parsed: number; valid: number; acc: number; retries: number; ms: number; cost: number; errors: number }
type ToolBenchRow = { strategy: string; n: number; tool: number; args: number; valid: number; calls: number; answer: number; ms: number; errors: number }

const pct = (v: number, n: number) => (n ? `${Math.round((100 * v) / n)}%` : '–')
const Ok = ({ ok }: { ok: boolean }) => ok ? <CheckCircle2 className="inline h-4 w-4 text-emerald-400" /> : <XCircle className="inline h-4 w-4 text-red-400" />

function strategiesFor(model: string) {
  const native = model.startsWith('openai:') || model.startsWith('oss:')
  return { prompt: true, retry: true, native, constrained: model.startsWith('local:') }
}

export default function StructuredOutputs() {
  const { system } = useSystem()
  const [p, setP] = useState<Presets | null>(null)
  const [tab, setTab] = useState<'schema' | 'tools' | 'bench'>('schema')
  const [picked, setModel] = useState('')
  const model = picked || system?.default_model || ''
  const [preset, setPreset] = useState('support_ticket')
  const [schema, setSchema] = useState('')
  const [input, setInput] = useState('')
  const [strategy, setStrategy] = useState('retry')
  const [retries, setRetries] = useState(2)
  const [res, setRes] = useState<RunRes | null>(null)
  const [check, setCheck] = useState<Attempt | null>(null)
  const [prompt, setPrompt] = useState('')
  const [toolStrategy, setToolStrategy] = useState('prompt')
  const [toolRes, setToolRes] = useState<ToolRes | null>(null)
  const [bench, setBench] = useState<BenchRow[]>([])
  const [toolBench, setToolBench] = useState<ToolBenchRow[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.get<Presets>('/structured/presets').then((r) => {
      setP(r); setSchema(JSON.stringify(r.schemas.support_ticket.schema, null, 2)); setInput(r.schemas.support_ticket.input)
      setPrompt(r.eval.tools[0].prompt)
    }).catch((e) => setError(e.message))
  }, [])

  const allowed = strategiesFor(model)
  const pick = (id: string) => {
    if (!p) return
    setPreset(id); setSchema(JSON.stringify(p.schemas[id].schema, null, 2)); setInput(p.schemas[id].input); setRes(null); setCheck(null)
  }
  const parsedSchema = () => { try { return JSON.parse(schema) } catch { throw new Error('The schema is not valid JSON') } }
  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const generate = () => run('Generating…', async () => {
    setRes(await api.post<RunRes>('/structured/run', { schema: parsedSchema(), input, model, strategy, max_retries: retries }))
  })
  const validateOnly = () => run('Validating…', async () => {
    const text = res?.attempts.at(-1)?.raw ?? '{}'
    setCheck(await api.post<Attempt>('/structured/validate', { schema: parsedSchema(), text: window.prompt('JSON to validate', text) ?? text }))
  })
  const callTools = () => run('Calling tools…', async () => {
    setToolRes(await api.post<ToolRes>('/structured/tools', { prompt, model, strategy: toolStrategy }))
  })

  const runBench = () => run('Benchmarking…', async () => {
    if (!p) return
    const strats = Object.keys(p.strategies).filter((s) => allowed[s as keyof typeof allowed])
    const rows: BenchRow[] = strats.map((s) => ({ strategy: s, n: 0, parsed: 0, valid: 0, acc: 0, retries: 0, ms: 0, cost: 0, errors: 0 }))
    setBench([...rows])
    for (const c of p.eval.extraction) {
      for (const row of rows) {
        setBusy(`Benchmarking ${c.id} with ${row.strategy}…`)
        try {
          const r = await api.post<RunRes>('/structured/run', { case_id: c.id, model, strategy: row.strategy, max_retries: 2 })
          row.parsed += +r.parsed; row.valid += +r.valid; row.acc += r.accuracy?.score ?? 0; row.retries += r.retries
          row.ms += r.usage.latency_ms ?? 0; row.cost += r.usage.cost_usd ?? 0
        } catch { row.errors += 1 }
        row.n += 1
        setBench(rows.map((x) => ({ ...x })))
      }
    }
    const tstrats = ['prompt', 'native', 'constrained'].filter((s) => allowed[s as keyof typeof allowed])
    const trows: ToolBenchRow[] = tstrats.map((s) => ({ strategy: s, n: 0, tool: 0, args: 0, valid: 0, calls: 0, answer: 0, ms: 0, errors: 0 }))
    setToolBench([...trows])
    for (const c of p.eval.tools) {
      for (const row of trows) {
        setBusy(`Benchmarking tool task ${c.id} with ${row.strategy}…`)
        try {
          const r = await api.post<ToolRes>('/structured/tools', { case_id: c.id, model, strategy: row.strategy })
          const s = r.score!
          row.tool += +s.tool_ok; row.args += +s.args_ok; row.valid += s.valid_calls; row.calls += s.calls; row.answer += +s.answer_ok
          row.ms += r.usage.latency_ms ?? 0
        } catch { row.errors += 1 }
        row.n += 1
        setToolBench(trows.map((x) => ({ ...x })))
      }
    }
  })

  const last = res?.attempts.at(-1)
  return (
    <div>
      <PageHeader title="Structured Outputs & Function Calling"
        subtitle="Get JSON that matches a JSON Schema, and let a model call typed tools. Compare four ways to do it: asking in the prompt, validating and retrying with the errors, the provider's native strict mode, and constrained decoding on the local model, where the decoder only allows tokens that keep the output valid."
        concepts={['JSON Schema', 'Validation errors as feedback', 'Retries', 'Strict mode / JSON mode', 'Constrained decoding', 'Tool calling', 'Argument validation', 'Field accuracy']} />
      <div className="mb-4 flex flex-wrap items-center gap-2">
        {p && <ModelSelect models={system?.models ?? []} value={model} onChange={setModel} />}
        {(['schema', 'tools', 'bench'] as const).map((t) => (
          <button key={t} className={tab === t ? 'btn' : 'btn-ghost'} onClick={() => setTab(t)}>
            {{ schema: 'JSON Schema playground', tools: 'Function calling', bench: 'Benchmark' }[t]}
          </button>
        ))}
        {busy && <Spinner label={busy} />}
      </div>
      <ErrorBox error={error} />

      {tab === 'schema' && p && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <div className="card space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(p.schemas).map(([id, s]) => (
                <button key={id} className={preset === id ? 'btn text-xs' : 'btn-ghost text-xs'} onClick={() => pick(id)}>{s.title}</button>
              ))}
            </div>
            <label className="block text-xs text-slate-400">Input text
              <textarea className="input mt-1 h-24 font-mono text-xs" value={input} onChange={(e) => setInput(e.target.value)} />
            </label>
            <label className="block text-xs text-slate-400">JSON Schema (editable)
              <textarea className="input mt-1 h-72 font-mono text-xs" value={schema} onChange={(e) => setSchema(e.target.value)} spellCheck={false} />
            </label>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select className="input max-w-[14rem]" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                {Object.entries(p.strategies).map(([k, d]) => (
                  <option key={k} value={k} disabled={!allowed[k as keyof typeof allowed]}>{k}: {d}</option>
                ))}
              </select>
              {strategy === 'retry' && <label>Max retries <input type="number" min={0} max={4} className="input w-16" value={retries} onChange={(e) => setRetries(+e.target.value)} /></label>}
              <button className="btn" disabled={!!busy || !allowed[strategy as keyof typeof allowed]} onClick={generate}><Play className="h-4 w-4" />Generate</button>
              <button className="btn-ghost" disabled={!!busy} onClick={validateOnly}><Braces className="h-4 w-4" />Validate JSON…</button>
            </div>
            {!allowed[strategy as keyof typeof allowed] && <p className="text-xs text-amber-300">{strategy === 'native' ? 'Native mode needs an OpenAI or OpenAI-compatible model.' : 'Constrained decoding needs the local model.'}</p>}
          </div>
          <div className="space-y-4">
            {res && last && (
              <div className="card space-y-2">
                <div className="flex items-center gap-2 text-sm"><Ok ok={res.valid} /> {res.valid ? 'Valid against the schema' : res.parsed ? 'Parsed, but invalid' : 'Not parseable JSON'}
                  <span className="text-xs text-slate-500">{res.attempts.length} attempt{res.attempts.length > 1 ? 's' : ''}</span></div>
                <pre className="max-h-80 overflow-auto rounded bg-slate-950 p-2 text-xs">{last.parsed ? JSON.stringify(res.value, null, 2) : last.raw}</pre>
                <UsageBadge usage={res.usage} />
              </div>
            )}
            {res && res.attempts.map((a, i) => (
              <details key={i} className="card text-xs" open={!a.valid}>
                <summary className="cursor-pointer"><Ok ok={a.valid} /> Attempt {i + 1} · {(a.latency_ms / 1000).toFixed(1)}s
                  {a.repairs.length > 0 && <span className="ml-2 text-amber-300">repairs: {a.repairs.join(', ')}</span>}
                  {a.notes && a.notes.length > 0 && <span className="ml-2 text-amber-300">{a.notes.join(', ')}</span>}</summary>
                <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2">{a.raw}</pre>
                {a.errors.map((e, j) => <div key={j} className="text-red-300"><span className="font-mono">{e.path}</span>: {e.message}</div>)}
              </details>
            ))}
            {check && (
              <div className="card text-xs">
                <div className="mb-1 text-sm"><Ok ok={check.valid} /> Validation only (no model)</div>
                {check.repairs.length > 0 && <div className="text-amber-300">Repairs: {check.repairs.join(', ')}</div>}
                {check.errors.map((e, j) => <div key={j} className="text-red-300"><span className="font-mono">{e.path}</span>: {e.message}</div>)}
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'tools' && p && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          <div className="card space-y-2 text-xs">
            <h2 className="text-sm font-medium">Tools</h2>
            {p.tools.map((t) => (
              <details key={t.name}><summary className="cursor-pointer font-mono text-indigo-300">{t.name}</summary>
                <div className="text-slate-400">{t.description}</div>
                <pre className="mt-1 overflow-auto rounded bg-slate-950 p-2">{JSON.stringify(t.parameters, null, 1)}</pre></details>
            ))}
          </div>
          <div className="space-y-4 xl:col-span-2">
            <div className="card space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {p.eval.tools.map((c) => <button key={c.id} className="btn-ghost text-xs" onClick={() => setPrompt(c.prompt)}>{c.id}</button>)}
              </div>
              <textarea className="input h-20" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
              <div className="flex items-center gap-2">
                <select className="input max-w-[14rem]" value={toolStrategy} onChange={(e) => setToolStrategy(e.target.value)}>
                  {['prompt', 'native', 'constrained'].map((s) => <option key={s} value={s} disabled={!allowed[s as keyof typeof allowed]}>{s}</option>)}
                </select>
                <button className="btn" disabled={!!busy || !allowed[toolStrategy as keyof typeof allowed]} onClick={callTools}><Wrench className="h-4 w-4" />Run</button>
              </div>
            </div>
            {toolRes && (
              <div className="card space-y-2 text-xs">
                {toolRes.trace.map((s, i) => (
                  <div key={i} className="rounded border border-slate-800 p-2">
                    {s.type === 'call' && <><Ok ok={!!s.valid} /> <span className="font-mono text-indigo-300">{s.tool}</span>(<span className="font-mono">{JSON.stringify(s.arguments)}</span>)
                      {s.errors?.map((e, j) => <div key={j} className="text-red-300">{e.path}: {e.message}</div>)}</>}
                    {s.type === 'result' && <div className="text-slate-400">→ <span className="font-mono">{JSON.stringify(s.result).slice(0, 400)}</span></div>}
                    {s.type === 'note' && <div className="text-amber-300">{s.text}</div>}
                    {s.type === 'final' && <div className="text-sm text-slate-100">{s.text}</div>}
                  </div>
                ))}
                <UsageBadge usage={toolRes.usage} />
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'bench' && p && (
        <div className="space-y-4">
          <div className="card flex flex-wrap items-center gap-3 text-sm">
            <span className="text-slate-400">{p.eval.extraction.length} extraction cases with gold fields and {p.eval.tools.length} tool tasks, run with every strategy this model supports.</span>
            <button className="btn" disabled={!!busy} onClick={runBench}><Play className="h-4 w-4" />Run benchmark</button>
          </div>
          {bench.length > 0 && (
            <div className="card overflow-x-auto">
              <h2 className="mb-2 text-sm font-medium">Extraction</h2>
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400"><tr><th>Strategy</th><th>Cases</th><th>Parsed</th><th>Schema-valid</th><th>Field accuracy</th><th>Avg retries</th><th>Avg time</th><th>Cost</th><th>Errors</th></tr></thead>
                <tbody>{bench.map((r) => (
                  <tr key={r.strategy} className="border-t border-slate-800"><td className="py-1 font-mono">{r.strategy}</td><td>{r.n}</td><td>{pct(r.parsed, r.n)}</td><td>{pct(r.valid, r.n)}</td>
                    <td>{pct(r.acc, r.n)}</td><td>{r.n ? (r.retries / r.n).toFixed(1) : '–'}</td><td>{r.n ? `${(r.ms / r.n / 1000).toFixed(1)}s` : '–'}</td><td>{fmtUSD(r.cost)}</td><td>{r.errors}</td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
          {toolBench.length > 0 && (
            <div className="card overflow-x-auto">
              <h2 className="mb-2 text-sm font-medium">Function calling</h2>
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400"><tr><th>Strategy</th><th>Tasks</th><th>Right tool</th><th>Right arguments</th><th>Valid calls</th><th>Correct answer</th><th>Avg time</th><th>Errors</th></tr></thead>
                <tbody>{toolBench.map((r) => (
                  <tr key={r.strategy} className="border-t border-slate-800"><td className="py-1 font-mono">{r.strategy}</td><td>{r.n}</td><td>{pct(r.tool, r.n)}</td><td>{pct(r.args, r.n)}</td>
                    <td>{r.calls ? `${r.valid}/${r.calls}` : '–'}</td><td>{pct(r.answer, r.n)}</td><td>{r.n ? `${(r.ms / r.n / 1000).toFixed(1)}s` : '–'}</td><td>{r.errors}</td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
