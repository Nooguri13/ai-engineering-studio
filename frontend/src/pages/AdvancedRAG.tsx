import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { BarChart3, Search, Send } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtUSD, streamSSE, type Hit, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Result = Hit & { ranks?: Record<string, number>; rerank_score?: number }
type Step = { step: string; ms: number; detail: string }
type SearchRes = { query: string; queries: string[]; results: Result[]; trace: Step[]; total_ms: number; cost_usd: number }
type Row = { preset: string; hit_rate: number; mrr: number; avg_ms: number; per_question: (number | null)[] }
type Bench = { k: number; questions: string[]; rows: Row[] }
type Opts = { mode: string; k: number; candidates: number; rerank: boolean; rewrite: boolean; multi_query: boolean; hyde: boolean; mmr: boolean }

const TOGGLES: { key: keyof Opts; label: string; hint: string }[] = [
  { key: 'rerank', label: 'Cross-encoder rerank', hint: 'Score each (query, chunk) pair jointly with ms-marco-MiniLM. Slower but more precise.' },
  { key: 'mmr', label: 'MMR diversity', hint: 'Maximal Marginal Relevance: avoid returning near-duplicate chunks.' },
  { key: 'rewrite', label: 'Query rewrite', hint: 'LLM turns a chatty question into a search query.' },
  { key: 'multi_query', label: 'Multi-query', hint: 'LLM writes 3 paraphrases; every ranking is fused with RRF.' },
  { key: 'hyde', label: 'HyDE', hint: 'Embed a hypothetical answer instead of the question.' },
]

export default function AdvancedRAG() {
  const { system } = useSystem()
  const [model, setModel] = useState('')
  const [query, setQuery] = useState('What is QLoRA?')
  const [opts, setOpts] = useState<Opts>({ mode: 'hybrid', k: 4, candidates: 20, rerank: true, rewrite: false, multi_query: false, hyde: false, mmr: false })
  const [res, setRes] = useState<SearchRes | null>(null)
  const [answer, setAnswer] = useState<{ text: string; usage?: Usage } | null>(null)
  const [bench, setBench] = useState<Bench | null>(null)
  const [benchK, setBenchK] = useState(1)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])
  const body = () => ({ query, model, ...opts })

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const search = () => run('Retrieving…', async () => { setAnswer(null); setRes(await api.post<SearchRes>('/rag/advanced/search', body())) })
  const chat = () => run('Retrieving and generating…', async () => {
    setAnswer({ text: '' })
    await streamSSE('/rag/advanced/chat', body(), (ev, data) => {
      if (ev === 'trace') setRes({ ...(data as Omit<SearchRes, 'results'>), results: [] })
      if (ev === 'sources') setRes((r) => r && { ...r, results: data as Result[] })
      if (ev === 'token') setAnswer((a) => ({ text: (a?.text ?? '') + (data as string), usage: a?.usage }))
      if (ev === 'error') setError(data as string)
      if (ev === 'done') setAnswer((a) => ({ text: a?.text ?? '', usage: data as Usage }))
    })
  })
  const benchmark = () => run('Benchmarking 4 retrievers on 14 questions…', async () => {
    await api.post('/rag/load-samples')
    setBench(await api.post<Bench>('/rag/advanced/benchmark', { k: benchK }))
  })

  return (
    <div>
      <PageHeader title="Advanced RAG" subtitle="Plain vector search misses exact keywords (acronyms, product names, numbers), and keyword search misses paraphrases. Production RAG combines both, fuses the rankings, reranks with a cross-encoder and lets an LLM rewrite the query. Toggle each stage, see a per-step trace, and benchmark the retrievers against each other."
        concepts={['BM25', 'Hybrid search', 'Reciprocal Rank Fusion', 'Cross-encoder reranking', 'MMR', 'Query rewriting', 'Multi-query', 'HyDE', 'Hit rate / MRR']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-3">
          <h2 className="font-medium">Retrieval pipeline</h2>
          <label className="block text-xs text-slate-400">Retriever
            <select className="input mt-1" value={opts.mode} onChange={(e) => setOpts({ ...opts, mode: e.target.value })}>
              <option value="vector">Vector (dense embeddings)</option>
              <option value="bm25">BM25 (keyword)</option>
              <option value="hybrid">Hybrid (vector + BM25, RRF)</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-slate-400">Top k<input type="number" min={1} max={20} className="input mt-1" value={opts.k} onChange={(e) => setOpts({ ...opts, k: Number(e.target.value) })} /></label>
            <label className="text-xs text-slate-400">Candidates<input type="number" min={1} max={100} className="input mt-1" value={opts.candidates} onChange={(e) => setOpts({ ...opts, candidates: Number(e.target.value) })} /></label>
          </div>
          {TOGGLES.map((t) => (
            <label key={t.key} className="flex items-start gap-2 text-sm" title={t.hint}>
              <input type="checkbox" className="mt-1" checked={opts[t.key] as boolean} onChange={(e) => setOpts({ ...opts, [t.key]: e.target.checked })} />
              <span>{t.label}<span className="block text-xs text-slate-500">{t.hint}</span></span>
            </label>
          ))}
          <label className="block text-xs text-slate-400">LLM (rewrite, HyDE, answer)
            <div className="mt-1">{system && <ModelSelect models={system.models} value={model} onChange={setModel} />}</div>
          </label>
          <p className="text-xs text-slate-500">Load the sample docs on the RAG Knowledge Base page or run the benchmark first.</p>
        </div>

        <div className="card space-y-3 xl:col-span-2">
          <div className="flex gap-2">
            <input className="input" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && search()} placeholder="Ask about your documents…" />
            <button className="btn-ghost" disabled={!!busy || !query.trim()} onClick={search}><Search className="h-4 w-4" />Search</button>
            <button className="btn" disabled={!!busy || !query.trim()} onClick={chat}><Send className="h-4 w-4" />Answer</button>
          </div>
          <div className="flex flex-wrap gap-1.5 text-xs">
            {['What is QLoRA?', 'What does ZCR tell you about audio?', 'How do recommenders handle brand-new users?', 'tts-1-hd voices'].map((q) => (
              <button key={q} className="chip hover:bg-slate-700" onClick={() => setQuery(q)}>{q}</button>
            ))}
          </div>
          <ErrorBox error={error} />
          {busy && <Spinner label={busy} />}
          {answer && (
            <div className="rounded-lg border border-slate-800 p-3 text-sm">
              <div className="prose-sm"><ReactMarkdown>{answer.text || '…'}</ReactMarkdown></div>
              <UsageBadge usage={answer.usage} />
            </div>
          )}
          {res && (
            <>
              <div>
                <h3 className="mb-1 text-sm font-medium">Trace · {res.total_ms} ms · {fmtUSD(res.cost_usd)}</h3>
                {res.queries.length > 1 || res.queries[0] !== res.query ? <div className="mb-1 text-xs text-slate-400">Queries: {res.queries.join(' | ')}</div> : null}
                <ol className="space-y-1 text-xs">
                  {res.trace.map((s, i) => (
                    <li key={i} className="flex gap-2 rounded border border-slate-800 px-2 py-1">
                      <span className="w-48 shrink-0 text-indigo-300">{s.step}</span>
                      <span className="w-16 shrink-0 text-slate-400">{s.ms} ms</span>
                      <span className="truncate text-slate-400" title={s.detail}>{s.detail}</span>
                    </li>
                  ))}
                </ol>
              </div>
              <div className="space-y-2">
                {res.results.map((r, i) => (
                  <div key={r.id} className="rounded-lg border border-slate-800 p-2 text-xs">
                    <div className="mb-1 flex flex-wrap justify-between gap-2">
                      <span className="text-indigo-300">#{i + 1} {r.metadata.source}</span>
                      <span className="flex flex-wrap gap-1.5 text-slate-400">
                        {Object.entries(r.ranks ?? {}).map(([k, v]) => <span key={k} className="chip">{k} rank {v}</span>)}
                        <span className="chip">{Object.keys(r.ranks ?? {}).length > 1 ? 'RRF' : 'score'} {r.score.toFixed(4)}</span>
                        {r.rerank_score !== undefined && <span className="chip text-emerald-300">rerank {r.rerank_score.toFixed(2)}</span>}
                      </span>
                    </div>
                    <div className="line-clamp-3 text-slate-400">{r.text}</div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="card space-y-3 xl:col-span-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-medium">Retriever benchmark</h2>
            <div className="flex items-center gap-2">
              <label className="text-xs text-slate-400">k <input type="number" min={1} max={10} className="input inline w-16" value={benchK} onChange={(e) => setBenchK(Number(e.target.value))} /></label>
              <button className="btn" disabled={!!busy} onClick={benchmark}><BarChart3 className="h-4 w-4" />Run benchmark</button>
            </div>
          </div>
          <p className="text-xs text-slate-500">14 questions from <code>retrieval_eval.json</code>. A hit means a top-k chunk contains the expected phrase. Some questions use exact keywords (QLoRA, tts-1-hd), others paraphrase (ZCR, brand-new users), so each single retriever misses something.</p>
          {bench && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="h-64">
                <ResponsiveContainer>
                  <BarChart data={bench.rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="preset" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #1e293b' }} />
                    <Legend />
                    <Bar dataKey="hit_rate" name={`hit rate@${bench.k}`} fill="#6366f1" />
                    <Bar dataKey="mrr" name="MRR" fill="#10b981" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-slate-400"><tr><th className="text-left">Question</th>{bench.rows.map((r) => <th key={r.preset} className="px-1">{r.preset}</th>)}</tr></thead>
                  <tbody>
                    {bench.questions.map((q, i) => (
                      <tr key={q} className="border-t border-slate-800">
                        <td className="py-1 pr-2">{q}</td>
                        {bench.rows.map((r) => <td key={r.preset} className={`text-center ${r.per_question[i] ? 'text-emerald-300' : 'text-red-400'}`}>{r.per_question[i] ?? 'miss'}</td>)}
                      </tr>
                    ))}
                    <tr className="border-t border-slate-700 text-slate-400"><td className="py-1">Avg latency</td>{bench.rows.map((r) => <td key={r.preset} className="text-center">{r.avg_ms} ms</td>)}</tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
