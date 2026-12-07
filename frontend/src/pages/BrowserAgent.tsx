import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, Globe, MousePointerClick, Play, Square, XCircle } from 'lucide-react'
import { api, fmtUSD, streamSSE } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, Stat } from '../components/ui'
import { useSystem } from '../useSystem'

type Task = { id: string; site: string; start: string; task: string; steps: number }
type Info = { tasks: Task[]; sites: string[]; allow_internet: boolean }
type Step = {
  step: number; url: string; title: string; thought?: string; summary?: string; target?: string; error?: string
  raw: string; ms: number; screenshot?: string | null
}
type Done = {
  answer: string; status: string; final_url: string; final_screenshot: string | null; seconds: number; steps: number
  usage: { calls: number; cost_usd: number; input_tokens: number; output_tokens: number }; success?: boolean; check?: string
}
type Row = {
  id: string; status: string; steps: number; optimal_steps: number; seconds: number; answer: string; calls: number
  success?: boolean; check?: string; trace: string[]
}
type Summary = { model: string; tasks: number; success_rate: number; avg_steps: number; avg_seconds: number; cost_usd: number }

const STATUS: Record<string, string> = {
  done: 'Agent said it was done', max_steps: 'Ran out of steps', stuck: 'Stopped: repeated the same action',
  errors: 'Stopped: 3 failed actions in a row', cancelled: 'Cancelled',
}

export default function BrowserAgent() {
  const { system } = useSystem()
  const [info, setInfo] = useState<Info | null>(null)
  const [tab, setTab] = useState<'run' | 'bench'>('run')
  const [picked, setModel] = useState('')
  const model = picked || system?.default_model || ''
  const [preset, setPreset] = useState('buy-monitors')
  const [task, setTask] = useState('')
  const [start, setStart] = useState('https://shop.demo/')
  const [maxSteps, setMaxSteps] = useState(12)
  const [steps, setSteps] = useState<Step[]>([])
  const [done, setDone] = useState<Done | null>(null)
  const [rows, setRows] = useState<Row[]>([])
  const [summary, setSummary] = useState<Summary | null>(null)
  const [busy, setBusy] = useState(false)
  const [abort, setAbort] = useState<AbortController | null>(null)
  const [zoom, setZoom] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { api.get<Info>('/browser/info').then(setInfo).catch((e) => setError(e.message)) }, [])
  const live = useRef<AbortController | null>(null)
  useEffect(() => () => live.current?.abort(), [])
  const current = info?.tasks.find((t) => t.id === preset)

  async function go(path: string, body: unknown, on: (ev: string, data: unknown) => void) {
    const ctl = new AbortController()
    live.current = ctl
    setBusy(true); setError(null); setAbort(ctl)
    try {
      await streamSSE(path, body, (ev, data) => {
        if (ev === 'error') setError((data as { detail: string }).detail)
        else on(ev, data)
      }, ctl.signal)
    } catch (e) {
      if (!ctl.signal.aborted) setError((e as Error).message)
    } finally { setBusy(false); setAbort(null) }
  }

  function run() {
    setSteps([]); setDone(null)
    const body = preset === 'custom' ? { task, start_url: start, model, max_steps: maxSteps } : { preset, model, max_steps: maxSteps }
    go('/browser/run', body, (ev, data) => {
      if (ev === 'step') setSteps((s) => [...s, data as Step])
      if (ev === 'done') setDone(data as Done)
    })
  }

  function bench() {
    setRows([]); setSummary(null)
    go('/browser/benchmark', { model, max_steps: maxSteps }, (ev, data) => {
      if (ev === 'task') setRows((r) => [...r, data as Row])
      if (ev === 'done') setSummary(data as Summary)
    })
  }

  const img = (b64: string) => `data:image/jpeg;base64,${b64}`

  return (
    <div className="space-y-6">
      <PageHeader title="Browser Agent"
        subtitle="An LLM drives a real headless Chromium through Playwright. Each step it reads the page as a numbered list of links, buttons and form fields plus the visible text, and answers with one JSON action: click, type, select, go to a URL, go back, or finish. The agent runs on three offline demo sites (a shop, a help center and an airline), so every run starts from the same state and a checker can grade the result."
        concepts={['Playwright', 'Observe → act loop', 'Element grounding', 'Tool use', 'Agent evaluation', 'URL allowlist']} />
      <ErrorBox error={error} />
      <div className="flex flex-wrap items-center gap-2">
        {(['run', 'bench'] as const).map((t) => (
          <button key={t} className={tab === t ? 'btn' : 'btn-ghost'} onClick={() => setTab(t)}>{t === 'run' ? 'Run a task' : 'Benchmark'}</button>
        ))}
        <span className="ml-auto" />
        {system && <ModelSelect models={system.models.filter((m) => !m.id.startsWith('echo:'))} value={model} onChange={setModel} />}
        <label className="text-sm">Max steps <input type="number" className="input w-16" min={1} max={25} value={maxSteps} onChange={(e) => setMaxSteps(Number(e.target.value))} /></label>
        {busy && <button className="btn-ghost" onClick={() => abort?.abort()}><Square className="h-4 w-4" />Stop</button>}
      </div>

      {tab === 'run' && (
        <>
          <section className="card space-y-3">
            <div className="flex flex-wrap items-end gap-3">
              <label className="text-sm">Task
                <select className="input w-auto" value={preset} onChange={(e) => setPreset(e.target.value)}>
                  {info?.tasks.map((t) => <option key={t.id} value={t.id}>{t.id} ({t.site})</option>)}
                  <option value="custom">Custom task…</option>
                </select>
              </label>
              <button className="btn" disabled={busy || !model || (preset === 'custom' && !task.trim())} onClick={run}><Play className="h-4 w-4" />Run agent</button>
              {busy && <Spinner label={`Step ${steps.length + 1}…`} />}
            </div>
            {preset !== 'custom' && current && (
              <p className="text-sm text-slate-300">“{current.task}” <span className="text-slate-500">· starts at {current.start} · a careful human needs about {current.steps} steps</span></p>
            )}
            {preset === 'custom' && (
              <div className="grid gap-2 md:grid-cols-[1fr_16rem]">
                <textarea className="input" rows={2} placeholder="e.g. Find the warranty length for monitors" value={task} onChange={(e) => setTask(e.target.value)} />
                <div>
                  <input className="input" list="sites" value={start} onChange={(e) => setStart(e.target.value)} />
                  <datalist id="sites">{info?.sites.map((s) => <option key={s} value={s} />)}</datalist>
                  <p className="text-xs text-slate-500">{info?.allow_internet ? 'Public websites allowed; private addresses blocked.' : 'Demo sites only (set BROWSER_ALLOW_INTERNET=true for the web).'}</p>
                </div>
              </div>
            )}
          </section>

          {done && (
            <section className={`card flex flex-wrap items-center gap-4 ${done.success === false ? 'border-red-800' : done.success ? 'border-emerald-700' : ''}`}>
              {done.success !== undefined && (done.success
                ? <CheckCircle2 className="h-6 w-6 text-emerald-400" /> : <XCircle className="h-6 w-6 text-red-400" />)}
              <div className="mr-auto">
                <div className="font-semibold">{done.success === undefined ? STATUS[done.status] : done.success ? 'Task completed' : 'Task failed'}</div>
                <div className="text-sm text-slate-400">{STATUS[done.status]}{done.answer && <> · answer: “{done.answer}”</>}</div>
                {done.check && <div className="text-xs text-slate-500">Checker: {done.check}</div>}
              </div>
              <span className="chip">{done.steps} steps</span><span className="chip">{done.seconds}s</span>
              <span className="chip">{done.usage.calls} LLM calls · {done.usage.input_tokens.toLocaleString()} tokens in</span>
              <span className="chip text-emerald-300">{fmtUSD(done.usage.cost_usd)}</span>
              {done.final_screenshot && <img src={img(done.final_screenshot)} alt="final page" className="h-24 cursor-zoom-in rounded border border-slate-700" onClick={() => setZoom(done.final_screenshot)} />}
            </section>
          )}

          <div className="space-y-3">
            {steps.map((s) => (
              <div key={s.step} className="card flex gap-4">
                {s.screenshot && <img src={img(s.screenshot)} alt={`step ${s.step}`} className="h-36 cursor-zoom-in rounded border border-slate-700" onClick={() => setZoom(s.screenshot!)} />}
                <div className="min-w-0 flex-1 space-y-1 text-sm">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="chip">Step {s.step}</span>
                    <span className="truncate text-xs text-slate-500">{s.url}</span>
                    <span className="ml-auto text-xs text-slate-500">{(s.ms / 1000).toFixed(1)}s</span>
                  </div>
                  {s.thought && <p className="text-slate-300">{s.thought}</p>}
                  {s.summary && <p className="flex items-center gap-1.5 font-mono text-indigo-300"><MousePointerClick className="h-4 w-4" />{s.summary}{s.target && <span className="text-slate-500">({s.target})</span>}</p>}
                  {s.error && <p className="text-amber-300">{s.error}</p>}
                  <details><summary className="cursor-pointer text-xs text-slate-500">Raw model reply</summary><pre className="whitespace-pre-wrap text-xs text-slate-400">{s.raw}</pre></details>
                </div>
              </div>
            ))}
            {!steps.length && !busy && <p className="text-sm text-slate-400">The red outline in each screenshot marks the element the agent chose. Small local models often pick the wrong element or skip a form field; the error is fed back so the agent can retry.</p>}
          </div>
        </>
      )}

      {tab === 'bench' && (
        <section className="card space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <p className="mr-auto text-sm text-slate-400">Runs all {info?.tasks.length ?? 8} tasks. A checker grades the final site state (cart, order, ticket, booking) or the answer, not the path taken.</p>
            <button className="btn" disabled={busy || !model} onClick={bench}><Play className="h-4 w-4" />Run benchmark</button>
            {busy && <Spinner label={`Task ${rows.length + 1} of ${info?.tasks.length ?? 8}…`} />}
          </div>
          {summary && (
            <div className="grid gap-3 sm:grid-cols-4">
              <Stat label="Success rate" value={`${Math.round(summary.success_rate * 100)}%`} icon={<Globe className="h-4 w-4" />} />
              <Stat label="Avg steps" value={summary.avg_steps} />
              <Stat label="Avg time" value={`${summary.avg_seconds}s`} />
              <Stat label="Cost" value={fmtUSD(summary.cost_usd)} />
            </div>
          )}
          {rows.length > 0 && (
            <div className="overflow-x-auto"><table className="w-full text-sm">
              <thead className="text-left text-slate-400"><tr><th>Task</th><th>Result</th><th>Steps (human)</th><th>Time</th><th>Trace</th></tr></thead>
              <tbody>{rows.map((r) => (
                <tr key={r.id} className="border-t border-slate-800 align-top">
                  <td className="py-1.5">{r.id}</td>
                  <td>{r.success ? <span className="text-emerald-400">pass</span> : <span className="text-red-400">fail</span>}<div className="text-xs text-slate-500">{STATUS[r.status]}</div></td>
                  <td>{r.steps} ({r.optimal_steps})</td><td>{r.seconds}s</td>
                  <td className="max-w-md text-xs text-slate-400">{r.trace.join(' → ')}</td>
                </tr>
              ))}</tbody>
            </table></div>
          )}
        </section>
      )}

      {zoom && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6" onClick={() => setZoom(null)}>
          <img src={img(zoom)} alt="screenshot" className="max-h-full max-w-full rounded" />
        </div>
      )}
    </div>
  )
}
