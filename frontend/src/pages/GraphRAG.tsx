import { useCallback, useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { BarChart3, BookOpen, Hammer, Send } from 'lucide-react'
import { api, streamSSE, type Hit, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, Stat, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type GNode = { id: string; label: string; degree: number; community: number; x: number; y: number }
type GEdge = { source: string; target: string; relation: string; weak: boolean }
type Stats = { built: boolean; nodes: number; edges: number; strong_edges?: number; communities: number }
type Triple = { source: string; target: string; subject: string; relation: string; object: string; weak: boolean; evidence: { text: string; source: string }[] }
type Path = { nodes: string[]; text: string; score: number }
type Seed = { id: string; label: string; match: string; score: number }
type GraphRes = { mode: 'local' | 'global'; seeds?: Seed[]; paths?: Path[]; triples?: Triple[]; nodes?: string[]; context: string; ms?: number }
type Entity = { id: string; label: string; sources: string[]; relations: Triple[] }
type BenchRow = { question: string; answer: string; hops: number; graph_hit: boolean; vector_hit: boolean; top_path: string | null; seeds: string[]; vector_sources: string[] }
type Bench = { k: number; graph_recall: number; vector_recall: number; top_path_accuracy: number; rows: BenchRow[] }

const COLORS = ['#818cf8', '#34d399', '#f472b6', '#fbbf24', '#60a5fa', '#f87171', '#a78bfa', '#2dd4bf', '#fb923c', '#a3e635']
const W = 760, H = 520

export default function GraphRAG() {
  const { system } = useSystem()
  const [model, setModel] = useState('')
  const [graph, setGraph] = useState<{ nodes: GNode[]; edges: GEdge[]; stats: Stats } | null>(null)
  const [weak, setWeak] = useState(false)
  const [question, setQuestion] = useState("In which city is the lab of Maya Chen's manager?")
  const [mode, setMode] = useState<'local' | 'global'>('local')
  const [hops, setHops] = useState(4)
  const [res, setRes] = useState<GraphRes | null>(null)
  const [baseline, setBaseline] = useState<Hit[] | null>(null)
  const [answer, setAnswer] = useState<{ text: string; usage?: Usage } | null>(null)
  const [entity, setEntity] = useState<Entity | null>(null)
  const [bench, setBench] = useState<Bench | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const loadView = useCallback((focus: string[] = []) =>
    api.get<{ nodes: GNode[]; edges: GEdge[]; stats: Stats }>(`/graph/view?limit=120&focus=${encodeURIComponent(focus.join(','))}`).then(setGraph), [])
  useEffect(() => { loadView().catch(() => undefined) }, [loadView])
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const highlight = useMemo(() => new Set(res?.nodes ?? []), [res])
  const pathNodes = useMemo(() => new Set(res?.paths?.[0]?.nodes ?? []), [res])
  const seeds = useMemo(() => new Set((res?.seeds ?? []).map((s) => s.id)), [res])

  const ask = () => run('Traversing the graph and answering…', async () => {
    setAnswer({ text: '' }); setBaseline(null); setRes(null)
    await streamSSE('/graph/ask', { question, mode, hops, model, compare: true }, (ev, data) => {
      if (ev === 'graph') { const g = data as GraphRes; setRes(g); if (g.nodes?.length) loadView(g.nodes) }
      if (ev === 'baseline') setBaseline(data as Hit[])
      if (ev === 'token') setAnswer((a) => ({ text: (a?.text ?? '') + (data as string), usage: a?.usage }))
      if (ev === 'error') setError(data as string)
      if (ev === 'done') setAnswer((a) => ({ text: a?.text ?? '', usage: data as Usage }))
    })
  })

  const nodes = graph?.nodes ?? []
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y)
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const px = (x: number) => 30 + ((x - minX) / (maxX - minX || 1)) * (W - 60)
  const py = (y: number) => 20 + ((y - minY) / (maxY - minY || 1)) * (H - 40)
  const active = highlight.size > 0

  return (
    <div>
      <PageHeader title="GraphRAG" subtitle="Vector RAG retrieves chunks that look like the question, so it fails when the answer is several facts away (who is Maya's manager, which lab do they run, where is it?). GraphRAG extracts entities and relations into a knowledge graph, links the question to graph nodes, walks the relations hop by hop and gives the LLM the reasoning paths. Community detection adds 'global' answers about the whole corpus."
        concepts={['Knowledge graphs', 'Entity & relation extraction', 'Entity linking', 'Multi-hop reasoning', 'Personalized PageRank', 'Louvain communities', 'Global vs local search', 'NetworkX']} />
      <div className="mb-4 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Entities" value={graph?.stats.nodes ?? 0} />
        <Stat label="Relations" value={graph?.stats.strong_edges ?? 0} />
        <Stat label="Co-mentions" value={(graph?.stats.edges ?? 0) - (graph?.stats.strong_edges ?? 0)} />
        <Stat label="Communities" value={graph?.stats.communities ?? 0} />
      </div>
      <div className="grid grid-cols-1 gap-4 2xl:grid-cols-5">
        <div className="card 2xl:col-span-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-medium">Knowledge graph</h2>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1.5 text-xs text-slate-400"><input type="checkbox" checked={weak} onChange={(e) => setWeak(e.target.checked)} />Show co-mentions</label>
              <button className="btn-ghost" disabled={!!busy} onClick={() => run('Loading Nimbus Labs docs and building…', async () => { await api.post('/graph/load-samples'); await loadView() })}><BookOpen className="h-4 w-4" />Load multi-hop samples</button>
              <button className="btn-ghost" disabled={!!busy} onClick={() => run('Extracting entities and relations…', async () => { await api.post('/graph/build', { extractor: 'rules' }); await loadView() })}><Hammer className="h-4 w-4" />Rebuild (rules)</button>
              <button className="btn-ghost" disabled={!!busy || model.startsWith('echo')} title="Ask the selected LLM to extract (subject | relation | object) triples from every chunk" onClick={() => run('LLM is extracting triples from every chunk…', async () => { await api.post('/graph/build', { extractor: 'llm', model }); await loadView() })}><Hammer className="h-4 w-4" />Rebuild (LLM)</button>
            </div>
          </div>
          {nodes.length ? (
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-slate-950">
              {graph!.edges.filter((e) => weak || !e.weak).map((e, i) => {
                const a = byId.get(e.source), b = byId.get(e.target)
                if (!a || !b) return null
                const on = pathNodes.has(e.source) && pathNodes.has(e.target)
                const lit = highlight.has(e.source) && highlight.has(e.target)
                return (
                  <g key={i}>
                    <line x1={px(a.x)} y1={py(a.y)} x2={px(b.x)} y2={py(b.y)} stroke={on ? '#fbbf24' : lit ? '#818cf8' : '#334155'} strokeWidth={on ? 2.5 : 1} strokeDasharray={e.weak ? '3 3' : undefined} opacity={active && !lit ? 0.25 : 0.9} />
                    {(on || (!active && !e.weak && nodes.length < 40)) && <text x={(px(a.x) + px(b.x)) / 2} y={(py(a.y) + py(b.y)) / 2} fill="#fcd34d" fontSize={9} textAnchor="middle">{e.relation}</text>}
                  </g>
                )
              })}
              {nodes.map((n) => {
                const dim = active && !highlight.has(n.id)
                return (
                  <g key={n.id} className="cursor-pointer" opacity={dim ? 0.3 : 1} onClick={() => run('Loading entity…', async () => setEntity(await api.get<Entity>(`/graph/entity/${encodeURIComponent(n.id)}`)))}>
                    <circle cx={px(n.x)} cy={py(n.y)} r={4 + Math.min(n.degree, 10)} fill={COLORS[n.community % COLORS.length] ?? '#64748b'} stroke={seeds.has(n.id) ? '#fff' : pathNodes.has(n.id) ? '#fbbf24' : 'none'} strokeWidth={2.5} />
                    {(n.degree > 2 || highlight.has(n.id)) && <text x={px(n.x) + 8} y={py(n.y) + 3} fill="#e2e8f0" fontSize={10}>{n.label}</text>}
                  </g>
                )
              })}
            </svg>
          ) : <p className="text-sm text-slate-500">No graph yet. Click "Load multi-hop samples" (fictional Nimbus Labs wiki: one short page per person, lab, project and grant).</p>}
          <p className="mt-2 text-xs text-slate-500">Colours are Louvain communities. White ring: entities linked from the question. Gold: the top-ranked reasoning path. Click a node to see its relations and evidence.</p>
          {entity && (
            <div className="mt-3 rounded-lg border border-slate-800 p-3 text-xs">
              <div className="mb-1 font-medium text-indigo-300">{entity.label} <span className="text-slate-500">· {entity.sources.join(', ')}</span></div>
              <ul className="space-y-1">
                {entity.relations.slice(0, 12).map((r, i) => (
                  <li key={i} className={r.weak ? 'text-slate-500' : ''}>{r.subject} <span className="text-amber-300">{r.relation}</span> {r.object} <span className="text-slate-500">— “{r.evidence[0]?.text}”</span></li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <div className="card space-y-3 2xl:col-span-2">
          <h2 className="font-medium">Ask a multi-hop question</h2>
          <textarea className="input h-16" value={question} onChange={(e) => setQuestion(e.target.value)} />
          <div className="flex flex-wrap gap-1.5 text-xs">
            {["Which organization awards the grant that funds the lab Raj Patel heads?", "Where is the partner of Sofia Rossi's lab headquartered?", 'Which model does the project led by Leo Garcia use?'].map((q) => (
              <button key={q} className="chip hover:bg-slate-700" onClick={() => { setQuestion(q); setMode('local') }}>{q}</button>
            ))}
            <button className="chip hover:bg-slate-700" onClick={() => { setQuestion('What are the main themes in these documents?'); setMode('global') }}>Global: main themes?</button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select className="input max-w-[9rem]" value={mode} onChange={(e) => setMode(e.target.value as 'local' | 'global')}>
              <option value="local">Local search</option>
              <option value="global">Global search</option>
            </select>
            <label className="text-xs text-slate-400">Hops <input type="number" min={1} max={4} className="input inline w-14" value={hops} onChange={(e) => setHops(Number(e.target.value))} /></label>
            {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
            <button className="btn" disabled={!!busy || !question.trim()} onClick={ask}><Send className="h-4 w-4" />Ask</button>
          </div>
          <ErrorBox error={error} />
          {busy && <Spinner label={busy} />}
          {res?.seeds && <div className="flex flex-wrap gap-1.5 text-xs">Linked: {res.seeds.map((s) => <span key={s.id} className="chip">{s.label} ({s.match})</span>)}{!res.seeds.length && <span className="text-amber-300">no entity found</span>}</div>}
          {res?.paths && res.paths.length > 0 && (
            <div className="space-y-1 text-xs">
              <div className="text-slate-400">Reasoning paths (ranked by hop similarity to the question)</div>
              {res.paths.slice(0, 3).map((p, i) => <div key={i} className={`rounded border px-2 py-1 ${i === 0 ? 'border-amber-600 text-amber-200' : 'border-slate-800 text-slate-300'}`}>{p.text} <span className="text-slate-500">({p.score})</span></div>)}
            </div>
          )}
          {answer && (
            <div className="rounded-lg border border-slate-800 p-3 text-sm">
              <div className="mb-1 text-xs text-slate-400">GraphRAG answer</div>
              <div className="prose-sm"><ReactMarkdown>{answer.text || '…'}</ReactMarkdown></div>
              <UsageBadge usage={answer.usage} />
            </div>
          )}
          {res && <details className="text-xs text-slate-400"><summary className="cursor-pointer">Graph context sent to the LLM</summary><pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap">{res.context}</pre></details>}
          {baseline && (
            <details className="text-xs text-slate-400">
              <summary className="cursor-pointer">Plain vector RAG would have retrieved: {baseline.map((h) => h.metadata.source).join(', ')}</summary>
              <div className="mt-1 space-y-1">{baseline.map((h) => <div key={h.id} className="rounded border border-slate-800 p-1.5">{h.text.slice(0, 220)}</div>)}</div>
            </details>
          )}
        </div>

        <div className="card space-y-3 2xl:col-span-5">
          <div className="flex items-center justify-between">
            <h2 className="font-medium">Multi-hop benchmark: GraphRAG vs vector RAG</h2>
            <button className="btn" disabled={!!busy} onClick={() => run('Running 8 multi-hop questions…', async () => { setBench(await api.post<Bench>('/graph/benchmark', { k: 3 })); await loadView() })}><BarChart3 className="h-4 w-4" />Run benchmark</button>
          </div>
          <p className="text-xs text-slate-500">Context recall: does the retrieved context contain the answer at all? Vector RAG gets the top 3 chunks; GraphRAG gets the facts within 4 hops of the linked entities. Questions are in <code>graph_eval.json</code>.</p>
          {bench && (
            <>
              <div className="grid grid-cols-3 gap-3">
                <Stat label="GraphRAG context recall" value={`${Math.round(bench.graph_recall * 100)}%`} />
                <Stat label={`Vector RAG recall (k=${bench.k})`} value={`${Math.round(bench.vector_recall * 100)}%`} />
                <Stat label="Answer on top path" value={`${Math.round(bench.top_path_accuracy * 100)}%`} />
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-left text-slate-400"><tr><th>Question</th><th>Answer</th><th>Hops</th><th>Graph</th><th>Vector</th><th>Top path</th></tr></thead>
                  <tbody>
                    {bench.rows.map((r) => (
                      <tr key={r.question} className="border-t border-slate-800 align-top">
                        <td className="py-1 pr-2">{r.question}</td><td>{r.answer}</td><td>{r.hops}</td>
                        <td className={r.graph_hit ? 'text-emerald-300' : 'text-red-400'}>{r.graph_hit ? 'found' : 'miss'}</td>
                        <td className={r.vector_hit ? 'text-emerald-300' : 'text-red-400'} title={r.vector_sources.join(', ')}>{r.vector_hit ? 'found' : 'miss'}</td>
                        <td className="text-slate-400">{r.top_path}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
