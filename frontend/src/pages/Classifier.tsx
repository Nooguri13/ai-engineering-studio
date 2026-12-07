import { useState } from 'react'
import { GraduationCap, Tags } from 'lucide-react'
import { api } from '../api'
import { ErrorBox, PageHeader, ScoreBar, Spinner } from '../components/ui'

type Score = { label: string; score: number }
type TrainResp = { model: string; samples: number; labels: string[]; accuracy: number; train_seconds: number; report: Record<string, { precision: number; recall: number; 'f1-score': number; support: number }> }
type Pred = { text: string; label: string; scores: Score[] }

export default function Classifier() {
  const [text, setText] = useState('My card was charged twice and I want my money back')
  const [labels, setLabels] = useState('billing, technical issue, account access, product feedback')
  const [zs, setZs] = useState<Score[] | null>(null)
  const [dataset, setDataset] = useState('')
  const [train, setTrain] = useState<TrainResp | null>(null)
  const [predIn, setPredIn] = useState('I forgot my password and the reset link expired\nThe dashboard shows a blank screen after login\nPlease add an export to PDF option')
  const [preds, setPreds] = useState<Pred[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const loadSample = () => run('Loading…', async () => {
    const d = await api.get<{ texts: string[]; labels: string[] }>('/ml/classify/sample-dataset')
    setDataset(d.texts.map((t, i) => `${d.labels[i]} | ${t}`).join('\n'))
  })
  const doTrain = () => run('Training…', async () => {
    const rows = dataset.split('\n').map((l) => l.split('|').map((s) => s.trim())).filter((r) => r.length === 2 && r[0] && r[1])
    setTrain(await api.post<TrainResp>('/ml/classify/train', { name: 'custom', labels: rows.map((r) => r[0]), texts: rows.map((r) => r[1]) }))
  })

  return (
    <div>
      <PageHeader title="Data Classification" subtitle="Two ways to classify text. Zero-shot needs no training data: the text embedding is compared to embeddings of the label descriptions. Supervised training learns a logistic-regression head on top of frozen pre-trained embeddings (transfer learning) and reports precision, recall and F1."
        concepts={['Zero-shot classification', 'Transfer learning', 'Model training', 'Evaluation metrics', 'scikit-learn', 'Embeddings']} />
      <ErrorBox error={error} />
      {busy && <Spinner label={busy} />}
      <div className="mt-2 grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="font-medium">Zero-shot</h2>
          <div><label className="label">Text</label><textarea className="input h-20" value={text} onChange={(e) => setText(e.target.value)} /></div>
          <div><label className="label">Candidate labels (comma separated)</label><input className="input" value={labels} onChange={(e) => setLabels(e.target.value)} /></div>
          <button className="btn" disabled={!!busy} onClick={() => run('Classifying…', async () => setZs((await api.post<{ scores: Score[] }>('/ml/classify/zero-shot', { text, labels: labels.split(',').map((s) => s.trim()).filter(Boolean) })).scores))}><Tags className="h-4 w-4" />Classify</button>
          {zs && <div>{zs.map((s) => <ScoreBar key={s.label} {...s} />)}</div>}
        </div>

        <div className="card space-y-3">
          <h2 className="font-medium">Train your own classifier</h2>
          <div className="flex items-center justify-between"><label className="label">Dataset: one "label | text" per line</label><button className="btn-ghost text-xs" onClick={loadSample}>Load support-ticket dataset</button></div>
          <textarea className="input h-40 font-mono text-xs" value={dataset} onChange={(e) => setDataset(e.target.value)} placeholder="billing | I was charged twice" />
          <button className="btn" disabled={!!busy || !dataset.trim()} onClick={doTrain}><GraduationCap className="h-4 w-4" />Train model</button>
          {train && (
            <div className="text-sm">
              <div className="mb-2 flex flex-wrap gap-2"><span className="chip">{train.samples} samples</span><span className="chip text-emerald-300">test accuracy {(train.accuracy * 100).toFixed(1)}%</span><span className="chip">{train.train_seconds}s</span></div>
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400"><tr><th>Label</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
                <tbody>{train.labels.map((l) => { const r = train.report[l]; return r && <tr key={l} className="border-t border-slate-800"><td className="py-1">{l}</td><td>{r.precision.toFixed(2)}</td><td>{r.recall.toFixed(2)}</td><td>{r['f1-score'].toFixed(2)}</td><td>{r.support}</td></tr> })}</tbody>
              </table>
              <div className="mt-4 space-y-2">
                <label className="label">Predict (one text per line)</label>
                <textarea className="input h-20" value={predIn} onChange={(e) => setPredIn(e.target.value)} />
                <button className="btn-ghost" onClick={() => run('Predicting…', async () => setPreds((await api.post<{ predictions: Pred[] }>('/ml/classify/predict', { name: 'custom', texts: predIn.split('\n').filter((s) => s.trim()) })).predictions))}>Predict</button>
                {preds.map((p) => <div key={p.text} className="flex justify-between gap-2 rounded-lg border border-slate-800 p-2 text-xs"><span className="text-slate-300">{p.text}</span><span className="chip shrink-0 text-indigo-300">{p.label} {(p.scores[0].score * 100).toFixed(0)}%</span></div>)}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
