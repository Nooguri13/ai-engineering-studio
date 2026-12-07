import { useEffect, useRef, useState } from 'react'
import { Play, Search, Square, X } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner } from '../components/ui'

type Item = { id: number; title: string; genres: string[]; count: number; score?: number }
type Row = { method: string; recall: number; ndcg: number; coverage: number; cold_recall: number | null; cold_users: number; users: number; ms_per_user: number }
type Point = { epoch: number; loss: number; val_recall: number }
type Result = { dataset: string; epochs: number; dim: number; train_seconds: number; rows: Row[]; curve: Point[]; params: number; stats: Record<string, number> }
type Status = { state: string; stage?: string; dataset?: string; curve?: Point[]; epochs?: number; result?: Result; error?: string }

const pct = (v: number | null) => (v === null ? '–' : `${(v * 100).toFixed(1)}%`)
const LISTS: [string, string][] = [['twotower', 'Two-tower'], ['classical', 'Classical (content + popularity)'], ['itemknn', 'Item-kNN CF'], ['popularity', 'Popularity']]

export default function TwoTower() {
  const [datasets, setDatasets] = useState<{ id: string; description: string }[]>([])
  const [dataset, setDataset] = useState('movielens-100k')
  const [epochs, setEpochs] = useState(10)
  const [dim, setDim] = useState(64)
  const [status, setStatus] = useState<Status | null>(null)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<number | null>(null)

  const poll = async () => {
    try {
      const s = await api.get<Status>('/recs/two-tower/status')
      setStatus(s)
      if (s.state === 'running') timer.current = window.setTimeout(poll, 1000)
    } catch (e) { setError(String(e)) }
  }
  useEffect(() => {
    api.get<{ datasets: { id: string; description: string }[] }>('/recs/two-tower/datasets').then((r) => setDatasets(r.datasets)).catch((e) => setError(String(e)))
    poll()
    return () => { if (timer.current) window.clearTimeout(timer.current) }
  }, [])

  const train = async () => {
    setError(null)
    try { await api.post('/recs/two-tower/train', { dataset, epochs, dim }); poll() } catch (e) { setError(String(e)) }
  }
  const running = status?.state === 'running'
  const result = status?.result
  const curve = running ? status?.curve ?? [] : result?.curve ?? []
  return (
    <div className="space-y-6">
      <PageHeader title="Two-tower recommender" subtitle="A neural retrieval model with a user tower and an item tower, trained on real ratings and compared with the classical recommenders on the same held-out data."
        concepts={['Two-tower retrieval', 'In-batch softmax', 'logQ correction', 'Leave-last-out evaluation', 'Recall@10 / NDCG@10']} />
      <div className="card space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-sm">Dataset<select className="input mt-1" value={dataset} onChange={(e) => setDataset(e.target.value)}>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.id}</option>)}</select></label>
          <label className="text-sm">Epochs<input type="number" className="input mt-1 w-24" min={1} max={30} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} /></label>
          <label className="text-sm">Embedding size<input type="number" className="input mt-1 w-24" min={8} max={256} value={dim} onChange={(e) => setDim(Number(e.target.value))} /></label>
          <button className="btn-primary" disabled={running} onClick={train}><Play size={16} /> Train and compare</button>
          {running && <button className="btn-secondary" onClick={() => api.post('/recs/two-tower/stop')}><Square size={16} /> Stop</button>}
        </div>
        <p className="text-xs text-slate-500">{datasets.find((d) => d.id === dataset)?.description}. Each user's newest liked item (rating 4+) is the test item and the one before it is the validation item; everything older is training data. MovieLens trains in about 20 s on CPU.</p>
        {running && <Spinner label={`${status?.stage}${status?.curve?.length ? `: epoch ${status.curve.length}/${status.epochs}` : ''}…`} />}
        {status?.state === 'error' && <ErrorBox error={status.error ?? 'Training failed'} />}
        {status?.state === 'stopped' && <p className="text-sm text-amber-700">Training stopped.</p>}
      </div>
      <ErrorBox error={error} />
      {curve.length > 0 && (
        <div className="card">
          <div className="mb-2 text-sm font-medium">Training: loss and validation Recall@10 per epoch</div>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={curve}>
              <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="epoch" /><YAxis yAxisId="l" /><YAxis yAxisId="r" orientation="right" tickFormatter={(v) => `${Math.round(v * 100)}%`} />
              <Tooltip /><Legend />
              <Line yAxisId="l" dataKey="loss" stroke="#6366f1" dot={false} /><Line yAxisId="r" dataKey="val_recall" name="val Recall@10" stroke="#16a34a" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      {result && (
        <div className="card space-y-2">
          <div className="text-sm font-medium">Test results on {result.dataset}: {result.rows[0].users} users, {result.stats.n_items} items · two-tower: {result.params.toLocaleString()} parameters, trained in {result.train_seconds} s</div>
          <table className="w-full text-sm">
            <thead><tr className="text-left text-slate-500"><th>Method</th><th>Recall@10</th><th>NDCG@10</th><th>Catalog coverage</th><th title="Test items with 5 or fewer training likes">Rare items Recall@10</th><th>ms / user</th></tr></thead>
            <tbody>{result.rows.map((r) => {
              const best = Math.max(...result.rows.map((x) => x.recall)) === r.recall
              return (
                <tr key={r.method} className={`border-t ${best ? 'font-semibold' : ''}`}>
                  <td>{r.method}</td><td>{pct(r.recall)}</td><td>{pct(r.ndcg)}</td><td>{pct(r.coverage)}</td><td>{pct(r.cold_recall)} <span className="text-xs text-slate-400">({r.cold_users})</span></td><td>{r.ms_per_user}</td>
                </tr>)
            })}</tbody>
          </table>
          <p className="text-xs text-slate-500">Recall@10: share of users whose held-out item is in their top 10. Coverage: share of the catalog that appears in anyone's top 10. Already-liked items are never recommended.</p>
        </div>
      )}
      <TryIt dataset={result?.dataset ?? dataset} trained={!!result} setError={setError} />
    </div>
  )
}

function TryIt({ dataset, trained, setError }: { dataset: string; trained: boolean; setError: (e: string | null) => void }) {
  const [q, setQ] = useState('')
  const [found, setFound] = useState<Item[]>([])
  const [liked, setLiked] = useState<Item[]>([])
  const [lists, setLists] = useState<Record<string, Item[]> | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { setLiked([]); setLists(null); setFound([]) }, [dataset])

  const find = async () => {
    try { setFound((await api.get<{ items: Item[] }>(`/recs/two-tower/items?dataset=${dataset}&q=${encodeURIComponent(q)}`)).items) } catch (e) { setError(String(e)) }
  }
  const run = async (hist: Item[]) => {
    setBusy(true)
    try { setLists((await api.post<{ lists: Record<string, Item[]> }>('/recs/two-tower/recommend', { dataset, history: hist.map((i) => i.id), k: 8 })).lists) } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  const toggle = (it: Item) => {
    const next = liked.some((l) => l.id === it.id) ? liked.filter((l) => l.id !== it.id) : [...liked, it]
    setLiked(next)
    if (next.length) run(next); else setLists(null)
  }
  return (
    <div className="card space-y-3">
      <div className="text-sm font-medium">Try it: pick items you like and compare the four recommenders</div>
      {!trained && <p className="text-xs text-amber-700">Train a model on this dataset first to see the two-tower list.</p>}
      <div className="flex gap-2">
        <input className="input flex-1" placeholder={dataset === 'movielens-100k' ? 'Search titles, e.g. Star Wars' : 'Search, e.g. space'} value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && find()} />
        <button className="btn-secondary" onClick={find}><Search size={16} /> Search</button>
      </div>
      {found.length > 0 && (
        <div className="flex flex-wrap gap-1">{found.map((it) => (
          <button key={it.id} className={`rounded border px-2 py-0.5 text-xs ${liked.some((l) => l.id === it.id) ? 'border-indigo-500 bg-indigo-50' : 'border-slate-200'}`} onClick={() => toggle(it)}>{it.title}</button>
        ))}</div>
      )}
      {liked.length > 0 && (
        <div className="flex flex-wrap gap-1 text-xs">Liked: {liked.map((it) => (
          <span key={it.id} className="flex items-center gap-1 rounded bg-indigo-100 px-2 py-0.5">{it.title}<button onClick={() => toggle(it)}><X size={12} /></button></span>
        ))}</div>
      )}
      {busy && <Spinner label="Scoring…" />}
      {lists && (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          {LISTS.filter(([k]) => lists[k]).map(([k, label]) => (
            <div key={k} className="rounded border border-slate-200 p-2">
              <div className="mb-1 text-sm font-medium">{label}</div>
              <ol className="list-decimal space-y-0.5 pl-5 text-xs">{lists[k].map((it) => (
                <li key={it.id} title={`${it.genres.join(', ')} · ${it.count} training likes`}>{it.title}</li>
              ))}</ol>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
