import { useEffect, useState } from 'react'
import { BarChart3, Play, Send, Table2 } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtUSD } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, Stat } from '../components/ui'
import { useSystem } from '../useSystem'

type Column = { name: string; type: string; references: string | null; samples: unknown[] }
type Table = { table: string; rows: number; columns: Column[] }
type Chart = { type: 'line' | 'bar' | 'kpi' | 'table' | 'empty'; x?: string; y?: string[]; value?: string }
type Attempt = { method: 'rules' | 'llm'; attempt?: number; sql: string; ok: boolean; error?: string | null }
type Result = { sql: string; columns: string[]; rows: (string | number | null)[][]; truncated: boolean; ms: number; chart: Chart; summary?: string; attempts?: Attempt[]; cost_usd?: number }
type BenchRow = { question: string; difficulty: string; correct: boolean; sql: string | null; gold_sql: string; error: string | null }
type Bench = { model: string; accuracy: number; rows: BenchRow[] }

const COLORS = ['#818cf8', '#34d399', '#f472b6', '#fbbf24']

function ResultChart({ res }: { res: Result }) {
  const { chart, columns, rows } = res
  if (chart.type === 'kpi') return <div className="py-6 text-center text-4xl font-semibold text-indigo-300">{String(rows[0][0])}<div className="text-xs font-normal text-slate-500">{chart.value}</div></div>
  if (chart.type !== 'line' && chart.type !== 'bar') return null
  const data = rows.map((r) => Object.fromEntries(columns.map((c, i) => [c, r[i]])))
  const Chart = chart.type === 'line' ? LineChart : BarChart
  return (
    <ResponsiveContainer width="100%" height={300}>
      <Chart data={data}>
        <CartesianGrid stroke="#1e293b" />
        <XAxis dataKey={chart.x} stroke="#64748b" fontSize={11} />
        <YAxis stroke="#64748b" fontSize={11} />
        <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
        {(chart.y?.length ?? 0) > 1 && <Legend />}
        {chart.y?.map((y, i) => chart.type === 'line'
          ? <Line key={y} dataKey={y} stroke={COLORS[i % 4]} dot={false} strokeWidth={2} />
          : <Bar key={y} dataKey={y} fill={COLORS[i % 4]} />)}
      </Chart>
    </ResponsiveContainer>
  )
}

export default function TextToSQL() {
  const { system } = useSystem()
  const [model, setModel] = useState('')
  const [tables, setTables] = useState<Table[]>([])
  const [examples, setExamples] = useState<string[]>([])
  const [question, setQuestion] = useState('Top 5 products by revenue in 2025')
  const [sql, setSql] = useState('')
  const [res, setRes] = useState<Result | null>(null)
  const [bench, setBench] = useState<Bench | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.get<{ tables: Table[]; examples: string[] }>('/sql/schema').then((r) => { setTables(r.tables); setExamples(r.examples) }).catch((e) => setError(e.message))
  }, [])
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const ask = () => run('Writing and running SQL…', async () => {
    const r = await api.post<Result>('/sql/ask', { question, model })
    setRes(r); setSql(r.sql)
  })
  const rerun = () => run('Running SQL…', async () => setRes(await api.post<Result>('/sql/run', { sql })))
  const rulesOnly = model.startsWith('echo:')

  return (
    <div>
      <PageHeader title="Text-to-SQL Agent" subtitle="Ask business questions in English over a sample e-commerce database. An LLM sees the schema (with sample values), writes SQLite, the query runs in a read-only sandbox, errors are fed back for self-correction, and the result is charted and summarized. Without an LLM, a rule-based semantic layer handles common metric-by-dimension questions."
        concepts={['Schema grounding', 'Few-shot SQL generation', 'Self-correction from execution errors', 'SQL sandboxing', 'Semantic layer', 'Execution accuracy', 'Auto-charting']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-4">
        <div className="card space-y-3 text-xs xl:col-span-1">
          <h2 className="text-sm font-medium">Schema</h2>
          {tables.map((t) => (
            <details key={t.table} open={t.table === 'orders'}>
              <summary className="cursor-pointer font-mono text-indigo-300">{t.table} <span className="text-slate-500">({t.rows} rows)</span></summary>
              <ul className="ml-3 mt-1 space-y-0.5">
                {t.columns.map((c) => (
                  <li key={c.name} title={`e.g. ${c.samples.join(', ')}`}><span className="font-mono">{c.name}</span> <span className="text-slate-500">{c.type}{c.references ? ` → ${c.references}` : ''}</span></li>
                ))}
              </ul>
            </details>
          ))}
          <p className="text-slate-500">Revenue counts completed orders only. The sandbox opens the file read-only and denies everything except reads, with a 3 s limit and 500-row cap.</p>
        </div>

        <div className="card space-y-3 xl:col-span-3">
          <div className="flex flex-wrap gap-2">
            <input className="input flex-1" value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && !busy && ask()} />
            {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
            <button className="btn" disabled={!!busy || question.trim().length < 3} onClick={ask}><Send className="h-4 w-4" />Ask</button>
          </div>
          <div className="flex flex-wrap gap-1.5 text-xs">{examples.map((q) => <button key={q} className="chip hover:bg-slate-700" onClick={() => setQuestion(q)}>{q}</button>)}</div>
          {rulesOnly && <p className="text-xs text-amber-300">No LLM selected: using the rule-based semantic layer (revenue, orders, customers, units, average order value by month, category, product, country, segment or customer). Pick an LLM for anything else.</p>}
          <ErrorBox error={error} />
          {busy && <Spinner label={busy} />}
          {res && (
            <>
              {res.summary && <div className="rounded-lg border border-indigo-800 bg-indigo-950/40 p-3 text-sm">{res.summary}</div>}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Generated SQL (editable)</span>
                  <span>{res.ms} ms · {res.rows.length}{res.truncated ? '+' : ''} rows{res.cost_usd ? ` · ${fmtUSD(res.cost_usd)}` : ''}</span>
                </div>
                <textarea className="input h-28 font-mono text-xs" value={sql} onChange={(e) => setSql(e.target.value)} />
                <button className="btn-ghost" disabled={!!busy || !sql.trim()} onClick={rerun}><Play className="h-4 w-4" />Run edited SQL</button>
              </div>
              {res.attempts && res.attempts.length > 1 && (
                <details className="text-xs text-slate-400" open>
                  <summary className="cursor-pointer">Self-correction: {res.attempts.length} attempts</summary>
                  {res.attempts.map((a, i) => <div key={i} className="mt-1 rounded border border-slate-800 p-2"><span className={a.ok ? 'text-emerald-300' : 'text-red-400'}>Attempt {a.attempt}: {a.ok ? 'ok' : a.error}</span><pre className="mt-1 whitespace-pre-wrap font-mono">{a.sql}</pre></div>)}
                </details>
              )}
              <ResultChart res={res} />
              <div className="max-h-72 overflow-auto">
                <table className="w-full text-xs">
                  <thead className="sticky top-0 bg-slate-900 text-left text-slate-400"><tr>{res.columns.map((c) => <th key={c} className="py-1 pr-3">{c}</th>)}</tr></thead>
                  <tbody>{res.rows.map((r, i) => <tr key={i} className="border-t border-slate-800">{r.map((v, j) => <td key={j} className="py-1 pr-3">{String(v)}</td>)}</tr>)}</tbody>
                </table>
              </div>
            </>
          )}
        </div>

        <div className="card space-y-3 xl:col-span-4">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 font-medium"><Table2 className="h-4 w-4" />Execution-accuracy benchmark</h2>
            <button className="btn" disabled={!!busy} onClick={() => run('Running 10 questions…', async () => setBench(await api.post<Bench>('/sql/benchmark', { model })))}><BarChart3 className="h-4 w-4" />Run with selected model</button>
          </div>
          <p className="text-xs text-slate-500">Each generated query is executed and its result set compared to a hand-written gold query (order and column names ignored), the metric used by the Spider and BIRD text-to-SQL benchmarks. Questions are in <code>sql_eval.json</code>.</p>
          {bench && (
            <>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                <Stat label="Execution accuracy" value={`${Math.round(bench.accuracy * 100)}%`} />
                {['easy', 'medium', 'hard'].map((d) => {
                  const rows = bench.rows.filter((r) => r.difficulty === d)
                  return <Stat key={d} label={d} value={`${rows.filter((r) => r.correct).length}/${rows.length}`} />
                })}
              </div>
              <table className="w-full text-xs">
                <thead className="text-left text-slate-400"><tr><th>Question</th><th>Level</th><th>Result</th><th>Generated SQL</th></tr></thead>
                <tbody>
                  {bench.rows.map((r) => (
                    <tr key={r.question} className="border-t border-slate-800 align-top">
                      <td className="py-1 pr-2">{r.question}</td><td>{r.difficulty}</td>
                      <td className={r.correct ? 'text-emerald-300' : 'text-red-400'}>{r.correct ? 'correct' : r.error ? 'error' : 'wrong'}</td>
                      <td className="font-mono text-slate-400" title={`Gold: ${r.gold_sql}`}>{r.sql ?? r.error}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
