import { useRef, useState } from 'react'
import { FileUp, Play, ScanSearch } from 'lucide-react'
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner } from '../components/ui'

type Row = { index: number; anomaly: boolean; score: number; top_feature: string; z: number; values: Record<string, string | number | null> }
type Resp = { rows: number; features: string[]; anomalies: number; results: Row[] }
type TextRes = { text: string; distance: number; z: number; anomaly: boolean }

export default function Anomaly() {
  const [data, setData] = useState<Resp | null>(null)
  const [contam, setContam] = useState(0.05)
  const [x, setX] = useState(''); const [y, setY] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [texts, setTexts] = useState('How do I reset my password?\nI cannot log into my account\nMy password reset email never arrived\nLogin fails with an error\nWhat is the best pizza topping?\nTwo-factor code is not working')
  const [textRes, setTextRes] = useState<TextRes[]>([])
  const fileRef = useRef<HTMLInputElement>(null)

  const handle = async (p: Promise<Resp>) => {
    setBusy(true); setError(null)
    try { const r = await p; setData(r); setX(r.features[0]); setY(r.features[2] ?? r.features[1] ?? r.features[0]) }
    catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const sample = () => handle(api.get<Resp>(`/ml/anomaly/sample?contamination=${contam}`))
  const upload = (f: File) => { const fd = new FormData(); fd.append('file', f); fd.append('contamination', String(contam)); handle(api.form<Resp>('/ml/anomaly/csv', fd)) }

  const pts = (flag: boolean) => (data?.results ?? []).filter((r) => r.anomaly === flag).map((r) => ({ x: Number(r.values[x]), y: Number(r.values[y]), ...r }))
  const top = (data?.results ?? []).filter((r) => r.anomaly).sort((a, b) => b.score - a.score)

  return (
    <div>
      <PageHeader title="Anomaly Detection" subtitle="Unsupervised outlier detection. An Isolation Forest finds suspicious credit-card transactions in tabular data (or in any CSV you upload), with z-scores to explain which feature made each one stand out. Embedding distance finds semantic outliers in text."
        concepts={['Anomaly detection', 'Isolation Forest', 'Fraud detection', 'Unsupervised learning', 'Explainability', 'Semantic outliers']} />
      <div className="card mb-4 flex flex-wrap items-center gap-3">
        <button className="btn" disabled={busy} onClick={sample}><Play className="h-4 w-4" />Analyze sample transactions</button>
        <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
        <button className="btn-ghost" disabled={busy} onClick={() => fileRef.current?.click()}><FileUp className="h-4 w-4" />Upload CSV</button>
        <label className="flex items-center gap-2 text-sm">Contamination {(contam * 100).toFixed(0)}%<input type="range" min={0.01} max={0.2} step={0.01} value={contam} onChange={(e) => setContam(+e.target.value)} /></label>
        {busy && <Spinner label="Fitting Isolation Forest…" />}
      </div>
      <ErrorBox error={error} />
      {data && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          <div className="card xl:col-span-2">
            <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
              <span className="chip">{data.rows} rows</span><span className="chip text-red-300">{data.anomalies} anomalies</span>
              <span className="ml-auto">X</span><select className="input max-w-[200px]" value={x} onChange={(e) => setX(e.target.value)}>{data.features.map((f) => <option key={f}>{f}</option>)}</select>
              <span>Y</span><select className="input max-w-[200px]" value={y} onChange={(e) => setY(e.target.value)}>{data.features.map((f) => <option key={f}>{f}</option>)}</select>
            </div>
            <ResponsiveContainer width="100%" height={420}>
              <ScatterChart>
                <CartesianGrid stroke="#1e293b" />
                <XAxis type="number" dataKey="x" name={x} tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis type="number" dataKey="y" name={y} tick={{ fill: '#64748b', fontSize: 11 }} />
                <ZAxis range={[30, 30]} />
                <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                <Scatter name="normal" data={pts(false)} fill="#6366f1" fillOpacity={0.6} />
                <Scatter name="anomaly" data={pts(true)} fill="#ef4444" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="card">
            <h2 className="mb-2 font-medium">Most anomalous rows</h2>
            <div className="max-h-[440px] space-y-2 overflow-y-auto pr-1">
              {top.map((r) => (
                <div key={r.index} className="rounded-lg border border-red-900/60 p-2 text-xs">
                  <div className="flex justify-between"><span>Row {r.index}{r.values.transaction_id ? ` · ${r.values.transaction_id}` : ''}</span><span className="text-red-300">score {r.score}</span></div>
                  <div className="mt-1 text-slate-400">Driver: <span className="text-slate-200">{r.top_feature}</span> = {String(r.values[r.top_feature])} (z = {r.z})</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
      <div className="card mt-4 space-y-3">
        <h2 className="font-medium">Semantic outliers in text</h2>
        <textarea className="input h-32" value={texts} onChange={(e) => setTexts(e.target.value)} />
        <button className="btn" onClick={async () => setTextRes((await api.post<{ results: TextRes[] }>('/ml/anomaly/text', { texts: texts.split('\n').filter((t) => t.trim()), threshold: 1.5 })).results)}><ScanSearch className="h-4 w-4" />Find outliers</button>
        <div className="space-y-1">{textRes.map((r) => <div key={r.text} className={`flex justify-between rounded-lg border p-2 text-sm ${r.anomaly ? 'border-red-800 bg-red-950/40' : 'border-slate-800'}`}><span>{r.text}</span><span className="text-xs text-slate-400">distance {r.distance} · z {r.z}</span></div>)}</div>
      </div>
    </div>
  )
}
