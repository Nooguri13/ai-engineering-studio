import { useEffect, useState } from 'react'
import { Search } from 'lucide-react'
import { CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Hit } from '../api'
import { PageHeader, Spinner } from '../components/ui'

type Point = { x: number; y: number; source: string; category: string; text: string }
const COLORS = ['#6366f1', '#22d3ee', '#f472b6', '#facc15', '#34d399', '#fb923c', '#a78bfa', '#f87171']

export default function EmbeddingMap() {
  const [points, setPoints] = useState<Point[]>([])
  const [q, setQ] = useState('')
  const [qp, setQp] = useState<{ x: number; y: number; text: string } | null>(null)
  const [hits, setHits] = useState<Hit[]>([])
  const [loading, setLoading] = useState(false)

  const load = async (query?: string) => {
    setLoading(true)
    try {
      const r = await api.get<{ points: Point[]; query: typeof qp }>(`/rag/embedding-map${query ? `?query=${encodeURIComponent(query)}` : ''}`)
      setPoints(r.points); setQp(r.query)
      if (query) setHits((await api.post<{ results: Hit[] }>('/rag/search', { query, k: 4 })).results)
    } finally { setLoading(false) }
  }
  useEffect(() => { load() }, [])
  const sources = [...new Set(points.map((p) => p.source))]

  return (
    <div>
      <PageHeader title="Embedding Explorer" subtitle="Every chunk in the vector database is a high-dimensional embedding (384 dimensions by default). This view projects them to 2-D with PCA so you can see how semantically similar text clusters together, and where your query lands."
        concepts={['Embeddings', 'Vector space', 'Cosine similarity', 'PCA / dimensionality reduction', 'Semantic search']} />
      <div className="card mb-4 flex gap-2">
        <input className="input" placeholder="Type a query to embed and plot it, e.g. 'speech recognition'" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && load(q)} />
        <button className="btn" onClick={() => load(q)} disabled={!q.trim()}><Search className="h-4 w-4" />Embed & search</button>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card xl:col-span-2">
          {loading && <Spinner label="Computing projection…" />}
          {!points.length && !loading ? <p className="text-sm text-slate-400">Add documents in the RAG Knowledge Base first.</p> : (
            <ResponsiveContainer width="100%" height={480}>
              <ScatterChart>
                <CartesianGrid stroke="#1e293b" />
                <XAxis type="number" dataKey="x" name="PC1" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis type="number" dataKey="y" name="PC2" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ payload }) => {
                  const p = payload?.[0]?.payload as Point | undefined
                  return p ? <div className="max-w-xs rounded border border-slate-700 bg-slate-900 p-2 text-xs"><div className="text-indigo-300">{p.source ?? 'query'}</div>{p.text}</div> : null
                }} />
                <Legend />
                {sources.map((s, i) => <Scatter key={s} name={s} data={points.filter((p) => p.source === s)} fill={COLORS[i % COLORS.length]} />)}
                {qp && <Scatter name="your query" data={[{ ...qp, source: 'query' }]} fill="#ffffff" shape="star" />}
              </ScatterChart>
            </ResponsiveContainer>
          )}
        </div>
        <div className="card">
          <h2 className="mb-2 font-medium">Nearest neighbours</h2>
          {hits.map((h) => (
            <div key={h.id} className="mb-2 rounded-lg border border-slate-800 p-2 text-xs">
              <div className="flex justify-between"><span className="text-indigo-300">{h.metadata.source}</span><span>{h.score.toFixed(3)}</span></div>
              <div className="mt-1 line-clamp-4 text-slate-400">{h.text}</div>
            </div>
          ))}
          {!hits.length && <p className="text-sm text-slate-500">Search to see the top-k chunks by cosine similarity.</p>}
        </div>
      </div>
    </div>
  )
}
