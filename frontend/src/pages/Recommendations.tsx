import { useEffect, useState } from 'react'
import { Eye, Search, ThumbsDown, ThumbsUp } from 'lucide-react'
import { api } from '../api'
import { PageHeader, Spinner } from '../components/ui'

type Item = { id: string; title: string; description: string; tags: string[]; level: string; type: string; rating: number; score?: number }
type RecResp = { strategy: string; items: Item[]; history?: number }

export default function Recommendations() {
  const [user, setUser] = useState('demo-user')
  const [catalog, setCatalog] = useState<Item[]>([])
  const [recs, setRecs] = useState<RecResp | null>(null)
  const [q, setQ] = useState('')
  const [found, setFound] = useState<Item[]>([])
  const [similar, setSimilar] = useState<{ base: Item; items: Item[] } | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => { api.get<{ items: Item[] }>('/ml/recs/catalog').then((r) => setCatalog(r.items)) }, [])
  useEffect(() => { api.get<RecResp>(`/ml/recs/user/${encodeURIComponent(user)}`).then(setRecs) }, [user])

  const act = async (item: Item, action: string) => {
    setBusy(true)
    try { setRecs(await api.post<RecResp>('/ml/recs/interact', { user_id: user, item_id: item.id, action })) } finally { setBusy(false) }
  }
  const showSimilar = async (item: Item) => setSimilar({ base: item, items: (await api.get<{ items: Item[] }>(`/ml/recs/similar/${item.id}`)).items })

  const ItemCard = ({ it }: { it: Item }) => (
    <div className="rounded-lg border border-slate-800 p-3 text-sm">
      <div className="flex justify-between gap-2"><span className="font-medium">{it.title}</span>{it.score !== undefined && <span className="text-xs text-indigo-300">{it.score.toFixed(3)}</span>}</div>
      <div className="mt-1 text-xs text-slate-400">{it.description}</div>
      <div className="mt-2 flex flex-wrap items-center gap-1">
        <span className="chip">{it.level}</span><span className="chip">{it.type}</span>
        {it.tags.map((t) => <span key={t} className="chip text-slate-400">#{t}</span>)}
      </div>
      <div className="mt-2 flex gap-1.5">
        <button className="btn-ghost px-2 py-1 text-xs" disabled={busy} onClick={() => act(it, 'like')}><ThumbsUp className="h-3 w-3" />Like</button>
        <button className="btn-ghost px-2 py-1 text-xs" disabled={busy} onClick={() => act(it, 'dislike')}><ThumbsDown className="h-3 w-3" /></button>
        <button className="btn-ghost px-2 py-1 text-xs" onClick={() => showSimilar(it)}><Eye className="h-3 w-3" />Similar</button>
      </div>
    </div>
  )

  return (
    <div>
      <PageHeader title="Recommendation System" subtitle="A hybrid recommender for an AI learning catalog. A content-based score (embedding similarity to your profile vector, built from your likes and dislikes) is blended with a collaborative popularity signal. New users get popularity-based recommendations to handle the cold-start problem."
        concepts={['Recommendation systems', 'Content-based filtering', 'Collaborative signal', 'Cold start', 'User embeddings', 'Semantic search']} />
      <div className="card mb-4 flex flex-wrap items-center gap-3">
        <label className="text-sm text-slate-400">User</label>
        <input className="input max-w-[200px]" value={user} onChange={(e) => setUser(e.target.value)} />
        <div className="ml-auto flex min-w-[300px] flex-1 gap-2">
          <input className="input" placeholder="Semantic search, e.g. 'how to make LLM apps cheaper'" value={q} onChange={(e) => setQ(e.target.value)}
            onKeyDown={async (e) => e.key === 'Enter' && setFound((await api.get<{ items: Item[] }>(`/ml/recs/search?q=${encodeURIComponent(q)}`)).items)} />
          <button className="btn" onClick={async () => setFound((await api.get<{ items: Item[] }>(`/ml/recs/search?q=${encodeURIComponent(q)}`)).items)}><Search className="h-4 w-4" /></button>
        </div>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card xl:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="font-medium">Recommended for {user}</h2>
            {recs && <span className="chip text-indigo-300">{recs.strategy}{recs.history ? ` · ${recs.history} interactions` : ''}</span>}
          </div>
          {busy && <Spinner label="Updating profile…" />}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">{recs?.items.map((it) => <ItemCard key={it.id} it={it} />)}</div>
        </div>
        <div className="space-y-4">
          {found.length > 0 && <div className="card space-y-2"><h2 className="font-medium">Search results</h2>{found.map((it) => <ItemCard key={it.id} it={it} />)}</div>}
          {similar && <div className="card space-y-2"><h2 className="font-medium">Similar to “{similar.base.title}”</h2>{similar.items.map((it) => <ItemCard key={it.id} it={it} />)}</div>}
          <div className="card space-y-2">
            <h2 className="font-medium">Full catalog ({catalog.length})</h2>
            <div className="max-h-[500px] space-y-2 overflow-y-auto pr-1">{catalog.map((it) => <ItemCard key={it.id} it={it} />)}</div>
          </div>
        </div>
      </div>
    </div>
  )
}
