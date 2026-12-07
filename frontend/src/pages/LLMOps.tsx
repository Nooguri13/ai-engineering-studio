import { useCallback, useEffect, useState } from 'react'
import { Activity, Database, FlaskConical, GitBranch, Play, Trash2 } from 'lucide-react'
import { api, fmtUSD } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, Stat } from '../components/ui'
import { useSystem } from '../useSystem'

type Version = { name: string; version: number; template: string; model: string | null; temperature: number; note: string; created: number; variables: string[] }
type Prompt = { name: string; versions: Version[]; labels: Record<string, number> }
type Span = { id: string; parent: string | null; name: string; start_ms: number; duration_ms: number; status: string; attrs: Record<string, unknown> }
type Trace = { id: string; name: string; started: number; duration_ms: number; status: string; attrs: Record<string, unknown>; spans?: Span[] }
type CacheHit = { hit: boolean; kind?: string; similarity?: number; cached_prompt?: string } | null
type RunRes = { answer: string; prompt_version: number; model: string; cache: CacheHit; trace: Trace; cost_usd: number; input_tokens: number; output_tokens: number }
type CacheStats = { entries: number; hits: number; saved_cost_usd: number; saved_latency_s: number; ttl_hours: number }
type Arm = { version: number; accuracy: number; avg_latency_ms: number; avg_tokens: number; cost_usd: number }
type ArmRow = { answer: string; score: number }
type AB = { n: number; model: string; summary: { A: Arm; B: Arm }; rows: { question: string; A: ArmRow; B: ArmRow }[]; diff: number; ci95: [number, number]; winner: 'A' | 'B' | null; verdict: string }
type Item = { question: string; context: string; expected: string[] }

function Waterfall({ trace }: { trace: Trace }) {
  const spans = trace.spans ?? []
  const depth = (s: Span): number => (s.parent ? 1 + depth(spans.find((p) => p.id === s.parent) ?? { ...s, parent: null }) : 0)
  const total = Math.max(trace.duration_ms, 1)
  return (
    <div className="space-y-1">
      <div className="text-xs text-slate-400">Trace {trace.id} · {trace.duration_ms.toFixed(1)} ms · {trace.status}</div>
      {spans.map((s) => (
        <div key={s.id} className="grid grid-cols-[180px_1fr_70px] items-center gap-2 text-xs">
          <span className="truncate font-mono" style={{ paddingLeft: depth(s) * 12 }} title={JSON.stringify(s.attrs)}>{s.name}</span>
          <div className="relative h-3 rounded bg-slate-900">
            <div className={`absolute h-3 rounded ${s.status === 'error' ? 'bg-red-500' : s.name.startsWith('cache') ? 'bg-emerald-500' : s.name.startsWith('llm') ? 'bg-indigo-500' : 'bg-slate-500'}`}
              style={{ left: `${(s.start_ms / total) * 100}%`, width: `${Math.max((s.duration_ms / total) * 100, 0.5)}%` }} />
          </div>
          <span className="text-right text-slate-400">{s.duration_ms.toFixed(1)} ms</span>
        </div>
      ))}
    </div>
  )
}

export default function LLMOps() {
  const { system } = useSystem()
  const [model, setModel] = useState('')
  const [prompts, setPrompts] = useState<Prompt[]>([])
  const [name, setName] = useState('support-answer')
  const [draft, setDraft] = useState('')
  const [note, setNote] = useState('')
  const [diff, setDiff] = useState<string[]>([])
  const [items, setItems] = useState<Item[]>([])
  const [values, setValues] = useState<Record<string, string>>({})
  const [target, setTarget] = useState('production')
  const isVersion = (t: string) => /^v\d+$/.test(t)
  const [useCache, setUseCache] = useState(true)
  const [threshold, setThreshold] = useState(0.92)
  const [run, setRun] = useState<RunRes | null>(null)
  const [traces, setTraces] = useState<Trace[]>([])
  const [trace, setTrace] = useState<Trace | null>(null)
  const [cache, setCache] = useState<CacheStats | null>(null)
  const [ab, setAb] = useState<AB | null>(null)
  const [arms, setArms] = useState<[number, number]>([1, 2])
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const prompt = prompts.find((p) => p.name === name)
  const versions = prompt?.versions ?? []
  const current = isVersion(target) ? versions.find((v) => `v${v.version}` === target) : versions.find((v) => v.version === prompt?.labels[target])
  const refresh = useCallback(async () => {
    const [p, t, c] = await Promise.all([
      api.get<{ prompts: Prompt[] }>('/llmops/prompts'), api.get<{ traces: Trace[] }>('/llmops/traces'), api.get<CacheStats>('/llmops/cache'),
    ])
    setPrompts(p.prompts); setTraces(t.traces); setCache(c)
  }, [])
  useEffect(() => {
    refresh().catch((e) => setError((e as Error).message))
    api.get<{ items: Item[] }>('/llmops/dataset').then((d) => {
      setItems(d.items); setValues({ question: d.items[0].question, context: d.items[0].context })
    }).catch(() => {})
  }, [refresh])
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])

  const act = async (label: string, fn: () => Promise<void>) => {
    if (busy) return
    setBusy(label); setError(null)
    try { await fn(); await refresh() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const runPrompt = () => act('Running prompt…', async () => {
    const r = await api.post<RunRes>('/llmops/run', {
      name, values, model, use_cache: useCache, threshold,
      ...(isVersion(target) ? { version: Number(target.slice(1)) } : { label: target }),
    })
    setRun(r); setTrace(r.trace)
  })
  const save = () => act('Saving version…', async () => {
    const v = await api.post<Version>('/llmops/prompts', { name, template: draft, note, temperature: current?.temperature ?? 0.2 })
    setNote(''); setTarget(`v${v.version}`)
  })
  const label = (l: string, v: number) => act('Moving label…', () => api.post(`/llmops/prompts/${name}/labels`, { label: l, version: v }).then(() => {}))
  const showDiff = () => act('Diffing…', async () => setDiff((await api.get<{ diff: string[] }>(`/llmops/prompts/${name}/diff?a=${arms[0]}&b=${arms[1]}`)).diff))
  const runAB = () => act(`A/B testing on ${items.length} questions…`, async () => setAb(await api.post<AB>('/llmops/abtest', { name, version_a: arms[0], version_b: arms[1], model })))
  const openTrace = (id: string) => act('Loading trace…', async () => setTrace(await api.get<Trace>(`/llmops/traces/${id}`)))
  const clearCache = () => act('Clearing cache…', () => api.del('/llmops/cache').then(() => {}))
  // Keyed on the template text, not the object: refresh() returns new objects and would wipe an unsaved draft.
  const currentTemplate = current?.template
  const currentVersion = current?.version
  useEffect(() => { if (currentTemplate !== undefined) setDraft(currentTemplate) }, [name, currentVersion, currentTemplate])

  return (
    <div className="space-y-6">
      <PageHeader title="LLMOps" subtitle="Run prompts like production software: versioned prompts with deploy labels, traced calls, a semantic cache and offline A/B tests with confidence intervals."
        concepts={['Tracing / spans', 'Prompt registry', 'Deploy labels', 'Semantic cache', 'A/B testing', 'Bootstrap CI']} />
      <div className="card flex flex-wrap items-center gap-3">
        <span className="label">Model</span>
        {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
        {busy && <Spinner label={busy} />}
      </div>
      <ErrorBox error={error} />

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><GitBranch className="h-4 w-4 text-indigo-300" />Prompt registry</h2>
          <select className="input" value={name} onChange={(e) => setName(e.target.value)}>{prompts.map((p) => <option key={p.name}>{p.name}</option>)}</select>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-400"><tr><th>Version</th><th>Note</th><th>Labels</th><th /></tr></thead>
            <tbody>{versions.map((v) => (
              <tr key={v.version} className="border-t border-slate-800">
                <td className="py-1 font-mono">v{v.version}</td>
                <td className="text-xs text-slate-300">{v.note}</td>
                <td className="text-xs">{Object.entries(prompt?.labels ?? {}).filter(([, n]) => n === v.version).map(([l]) => <span key={l} className="mr-1 rounded bg-indigo-500/20 px-1.5 text-indigo-200">{l}</span>)}</td>
                <td className="space-x-1 text-right">
                  <button className="btn-ghost text-xs" disabled={!!busy} onClick={() => label('production', v.version)}>→ prod</button>
                  <button className="btn-ghost text-xs" disabled={!!busy} onClick={() => label('staging', v.version)}>→ staging</button>
                </td>
              </tr>))}
            </tbody>
          </table>
          <div className="label">Template ({current ? `v${current.version}` : 'new'}) · variables: {current?.variables.join(', ') || '—'}</div>
          <textarea className="input h-40 font-mono text-xs" value={draft} onChange={(e) => setDraft(e.target.value)} />
          <div className="flex gap-2">
            <input className="input flex-1" placeholder="Change note, e.g. 'stricter grounding'" value={note} onChange={(e) => setNote(e.target.value)} />
            <button className="btn" disabled={!!busy || !draft.trim() || draft === current?.template} onClick={save}>Save as new version</button>
          </div>
          <p className="text-xs text-slate-500">Versions are immutable; deploying means moving the production label, so rollback is one click.</p>
        </div>

        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Play className="h-4 w-4 text-indigo-300" />Traced playground</h2>
          <div className="flex flex-wrap gap-2">{items.slice(0, 4).map((it) => <button key={it.question} className="btn-ghost text-xs" onClick={() => setValues({ question: it.question, context: it.context })}>{it.question}</button>)}</div>
          {(current?.variables ?? Object.keys(values)).map((k) => (
            <div key={k}><div className="label">{k}</div>
              <textarea className="input h-16 text-sm" value={values[k] ?? ''} onChange={(e) => setValues({ ...values, [k]: e.target.value })} /></div>
          ))}
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <select className="input w-auto" value={target} onChange={(e) => setTarget(e.target.value)}>
              {Object.keys(prompt?.labels ?? { production: 1 }).map((l) => <option key={l} value={l}>label: {l}</option>)}
              {versions.map((v) => <option key={v.version} value={`v${v.version}`}>v{v.version}</option>)}
            </select>
            <label className="flex items-center gap-1"><input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />Semantic cache</label>
            <label className="flex items-center gap-1">threshold <input type="range" min={0.8} max={1} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />{threshold.toFixed(2)}</label>
            <button className="btn" disabled={!!busy} onClick={runPrompt}><Play className="h-4 w-4" />Run</button>
          </div>
          {run && (
            <div className="space-y-2">
              <div className={`rounded-lg border p-2 text-xs ${run.cache?.hit ? 'border-emerald-800 bg-emerald-950/30 text-emerald-300' : 'border-slate-700 text-slate-300'}`}>
                {run.cache?.hit ? `Cache hit (${run.cache.kind}, similarity ${run.cache.similarity}) — no LLM call, $0` : `Cache miss · ${run.input_tokens + run.output_tokens} tokens · ${fmtUSD(run.cost_usd)}`} · v{run.prompt_version} · {run.model}
              </div>
              <p className="whitespace-pre-wrap rounded-lg bg-slate-900 p-2 text-sm">{run.answer}</p>
            </div>
          )}
          {trace && <Waterfall trace={trace} />}
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[2fr_1fr]">
        <div className="card space-y-2">
          <h2 className="flex items-center gap-2 font-medium"><Activity className="h-4 w-4 text-indigo-300" />Recent traces</h2>
          <div className="max-h-64 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="text-left text-slate-400"><tr><th>Time</th><th>Version</th><th>Model</th><th>Cache</th><th className="text-right">ms</th><th className="text-right">Cost</th></tr></thead>
              <tbody>{traces.map((t) => (
                <tr key={t.id} className={`cursor-pointer border-t border-slate-800 hover:bg-slate-900 ${t.status === 'error' ? 'text-red-300' : ''}`} onClick={() => openTrace(t.id)}>
                  <td className="py-1">{new Date(t.started * 1000).toLocaleTimeString()}</td>
                  <td>v{String(t.attrs.version ?? '?')}</td><td className="truncate">{String(t.attrs.model ?? '—')}</td>
                  <td>{String(t.attrs.cache ?? t.status)}</td><td className="text-right">{t.duration_ms.toFixed(0)}</td>
                  <td className="text-right">{typeof t.attrs.cost_usd === 'number' ? fmtUSD(t.attrs.cost_usd) : '—'}</td>
                </tr>))}
              </tbody>
            </table>
            {!traces.length && <p className="text-xs text-slate-500">Run a prompt to create a trace.</p>}
          </div>
        </div>
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Database className="h-4 w-4 text-indigo-300" />Semantic cache</h2>
          {cache && (
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Entries" value={cache.entries} /><Stat label="Hits" value={cache.hits} />
              <Stat label="Saved cost" value={fmtUSD(cache.saved_cost_usd)} /><Stat label="Saved time" value={`${cache.saved_latency_s}s`} />
            </div>
          )}
          <p className="text-xs text-slate-500">Exact SHA-256 match first, then embedding similarity ≥ threshold, scoped to model + temperature, {cache?.ttl_hours ?? 24} h TTL.</p>
          <button className="btn-ghost text-xs" disabled={!!busy} onClick={clearCache}><Trash2 className="h-3 w-3" />Clear cache</button>
        </div>
      </div>

      <div className="card space-y-3">
        <h2 className="flex items-center gap-2 font-medium"><FlaskConical className="h-4 w-4 text-indigo-300" />Offline A/B test</h2>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          A <select className="input w-auto" value={arms[0]} onChange={(e) => setArms([Number(e.target.value), arms[1]])}>{versions.map((v) => <option key={v.version} value={v.version}>v{v.version}</option>)}</select>
          vs B <select className="input w-auto" value={arms[1]} onChange={(e) => setArms([arms[0], Number(e.target.value)])}>{versions.map((v) => <option key={v.version} value={v.version}>v{v.version}</option>)}</select>
          <button className="btn-ghost" disabled={!!busy || arms[0] === arms[1]} onClick={showDiff}>Diff</button>
          <button className="btn" disabled={!!busy || arms[0] === arms[1]} onClick={runAB}>Run on {items.length} labeled questions</button>
        </div>
        {diff.length > 0 && (
          <pre className="max-h-48 overflow-auto rounded-lg bg-slate-900 p-2 text-xs">{diff.map((l, i) => (
            <div key={i} className={l.startsWith('+') && !l.startsWith('+++') ? 'text-emerald-300' : l.startsWith('-') && !l.startsWith('---') ? 'text-red-300' : 'text-slate-400'}>{l}</div>))}</pre>
        )}
        {ab && (
          <div className="space-y-3">
            <div className="grid gap-2 sm:grid-cols-2">
              {(['A', 'B'] as const).map((k) => (
                <div key={k} className={`rounded-lg border p-3 text-sm ${ab.winner === k ? 'border-emerald-700' : 'border-slate-800'}`}>
                  <div className="font-medium">{k}: v{ab.summary[k].version}</div>
                  <div className="text-xs text-slate-300">accuracy {(ab.summary[k].accuracy * 100).toFixed(0)}% · {ab.summary[k].avg_latency_ms} ms · {ab.summary[k].avg_tokens} tokens · {fmtUSD(ab.summary[k].cost_usd)}</div>
                </div>))}
            </div>
            <p className="text-sm">B − A accuracy: {ab.diff >= 0 ? '+' : ''}{(ab.diff * 100).toFixed(0)} pts, 95% CI [{(ab.ci95[0] * 100).toFixed(0)}, {(ab.ci95[1] * 100).toFixed(0)}] · {ab.verdict}</p>
            <table className="w-full text-xs">
              <thead className="text-left text-slate-400"><tr><th>Question</th><th>A</th><th>B</th></tr></thead>
              <tbody>{ab.rows.map((r) => (
                <tr key={r.question} className="border-t border-slate-800 align-top">
                  <td className="py-1 pr-2">{r.question}</td>
                  {(['A', 'B'] as const).map((k) => <td key={k} className={`pr-2 ${r[k].score ? 'text-emerald-300' : 'text-red-300'}`}>{r[k].answer.slice(0, 140)}</td>)}
                </tr>))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
