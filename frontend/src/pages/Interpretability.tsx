import { useEffect, useMemo, useState } from 'react'
import { Play } from 'lucide-react'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type Models = { models: Record<string, string>; default: string; classifiers: string[] }
type Stats = { previous_token: number[][]; first_token: number[][]; entropy: number[][] }
type Att = { tokens: string[]; layers: number; heads: number; layer: number; attention: number[][][]; mean: number[][]; stats: Stats }
type Induction = { score: number[][]; best: { layer: number; head: number; score: number }; copy_accuracy: number }
type Cell = { token: string; p: number }
type Lens = { tokens: string[]; layers: number; grid: Cell[][]; target: { p: number[]; rank: number[] }[]; predicted: string[]; last: Cell[][]; settles_at: number[] }
type TextShap = { classes: string[]; predicted: string; probs: number[]; base: number[]; tokens: string[]; values: number[][]; additivity_gap: number; deletion: { k: number; shap: number | null; random: number }[] }
type Tab = {
  features: string[]; rows: number; agreement: number; importance: Record<string, number>; means: Record<string, number>
  flagged: { index: number; id: string; score: number; z_top: string; shap_top: string }[]
  row: { index: number; values: Record<string, number | string>; z: Record<string, number>; shap: Record<string, number>; anomaly: boolean; score: number }
}

const show = (t: string) => t.replace(/\n/g, '↵').replace(/ /g, '·') || '∅'
const blue = (v: number) => `rgba(99,102,241,${Math.min(1, v).toFixed(3)})`
const signed = (v: number, max: number) => {
  const a = Math.min(1, Math.abs(v) / (max || 1))
  return v >= 0 ? `rgba(239,68,68,${a * 0.85})` : `rgba(59,130,246,${a * 0.85})`
}
type HeadStat = 'previous_token' | 'first_token' | 'entropy' | 'induction'
const STAT_HELP: Record<HeadStat, string> = {
  previous_token: 'Previous-token heads: each token mostly looks at the one right before it.',
  first_token: 'Attention sinks: heads that park their attention on the first token when nothing else is relevant.',
  entropy: 'Entropy: 0 = looks at one token, 1 = spreads attention evenly.',
  induction: 'Induction heads, measured on a random sequence repeated twice: in the second copy, a token attends to whatever followed it the first time. They let models copy patterns in context.',
}

function HeadMap({ data, layers, heads, sel, onPick }: { data: number[][]; layers: number; heads: number; sel: [number, number]; onPick: (l: number, h: number) => void }) {
  return (
    <div className="overflow-x-auto">
      <table className="text-[10px]">
        <thead><tr><th />{Array.from({ length: heads }, (_, h) => <th key={h} className="px-0.5 text-slate-500">{h}</th>)}</tr></thead>
        <tbody>{Array.from({ length: layers }, (_, l) => (
          <tr key={l}><td className="pr-1 text-right text-slate-500">L{l}</td>
            {Array.from({ length: heads }, (_, h) => (
              <td key={h} className="p-px">
                <button title={`Layer ${l}, head ${h}: ${data[l][h].toFixed(2)}`} onClick={() => onPick(l, h)}
                  className={`block h-4 w-5 rounded-sm ${sel[0] === l && sel[1] === h ? 'ring-2 ring-amber-400' : ''}`} style={{ background: blue(data[l][h]) }} />
              </td>
            ))}
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

function AttentionTab({ model }: { model: string }) {
  const [text, setText] = useState('When Mary and John went to the store, John gave a drink to')
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState<number | 'mean'>('mean')
  const [att, setAtt] = useState<Att | null>(null)
  const [ind, setInd] = useState<Induction | null>(null)
  const [stat, setStat] = useState<HeadStat>('previous_token')
  const [focus, setFocus] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function load(l = layer) {
    setBusy(true); setError(null)
    try { const r = await api.post<Att>('/interp/attention', { text, model, layer: l }); if (r.tokens.join('') !== att?.tokens.join('')) setFocus(null); setAtt(r); setLayer(l) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  async function induction() {
    setBusy(true); setError(null)
    try {
      const r = await api.post<Induction>('/interp/induction', { model })
      setInd(r); setStat('induction')
      if (att) { setHead(r.best.head); await load(r.best.layer) }
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  const m = att ? (head === 'mean' ? att.mean : att.attention[head]) : null
  const q = att ? (focus !== null && focus < att.tokens.length ? focus : att.tokens.length - 1) : 0
  const mapData = att ? (stat === 'induction' ? ind?.score : att.stats[stat]) : null
  return (
    <div className="space-y-4">
      <ErrorBox error={error} />
      <section className="card space-y-3">
        <div className="flex flex-wrap gap-2">
          <input className="input flex-1" value={text} onChange={(e) => setText(e.target.value)} placeholder="Up to 48 tokens" />
          <button className="btn" disabled={busy || !text.trim()} onClick={() => load()}><Play className="h-4 w-4" />Run</button>
          <button className="btn-ghost" disabled={busy} onClick={induction} title="Score every head on a repeated random sequence">Find induction heads</button>
        </div>
        {busy && <Spinner label="Running the model…" />}
        {ind && <p className="text-sm text-slate-300">Strongest induction head: <b>layer {ind.best.layer}, head {ind.best.head}</b> (score {ind.best.score}). On the repeated half the model predicts the next random token {Math.round(ind.copy_accuracy * 100)}% of the time, which it can only do by copying from context.</p>}
      </section>
      {att && m && (
        <div className="grid gap-4 lg:grid-cols-[1fr_auto]">
          <section className="card space-y-3">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <label>Layer <input type="range" min={0} max={att.layers - 1} value={layer} onChange={(e) => load(Number(e.target.value))} /> {layer}</label>
              <label>Head <select className="input w-auto" value={head} onChange={(e) => setHead(e.target.value === 'mean' ? 'mean' : Number(e.target.value))}>
                <option value="mean">average of all</option>{Array.from({ length: att.heads }, (_, h) => <option key={h} value={h}>{h}</option>)}
              </select></label>
            </div>
            <p className="text-xs text-slate-500">Click a token to see where it looks. Darker = more attention.</p>
            <div className="flex flex-wrap gap-1 font-mono text-sm">
              {att.tokens.map((t, i) => (
                <button key={i} onClick={() => setFocus(i)} className={`rounded px-1 ${i === q ? 'ring-2 ring-amber-400' : ''}`}
                  style={{ background: i <= q ? blue(m[q][i]) : undefined }} title={i <= q ? m[q][i].toFixed(3) : 'future token (masked)'}>{show(t)}</button>
              ))}
            </div>
            <div className="overflow-x-auto">
              <table className="font-mono text-[10px]">
                <thead><tr><th />{att.tokens.map((t, i) => <th key={i} className="h-16 align-bottom"><div className="w-4 origin-bottom-left translate-x-3 -rotate-60 whitespace-nowrap text-slate-400">{show(t)}</div></th>)}</tr></thead>
                <tbody>{att.tokens.map((t, r) => (
                  <tr key={r}><td className="whitespace-nowrap pr-1 text-right text-slate-400">{show(t)}</td>
                    {m[r].map((v, c) => <td key={c} className="p-px"><div className="h-4 w-4" title={`${show(t)} → ${show(att.tokens[c])}: ${v.toFixed(3)}`} style={{ background: c <= r ? blue(v) : 'transparent' }} /></td>)}
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </section>
          <section className="card space-y-2">
            <select className="input" value={stat} onChange={(e) => setStat(e.target.value as HeadStat)}>
              <option value="previous_token">Previous-token score</option><option value="first_token">First-token (sink) score</option>
              <option value="entropy">Entropy</option><option value="induction" disabled={!ind}>Induction score</option>
            </select>
            <p className="max-w-xs text-xs text-slate-400">{STAT_HELP[stat]} Click a head to view it.</p>
            {mapData && <HeadMap data={mapData} layers={att.layers} heads={att.heads} sel={[layer, head === 'mean' ? -1 : head]} onPick={(l, h) => { setHead(h); if (l !== layer) load(l) }} />}
          </section>
        </div>
      )}
    </div>
  )
}

function LensTab({ model }: { model: string }) {
  const [text, setText] = useState('The Eiffel Tower is in the city of')
  const [r, setR] = useState<Lens | null>(null)
  const [pos, setPos] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function run() {
    setBusy(true); setError(null)
    try { const x = await api.post<Lens>('/interp/logit-lens', { text, model }); setR(x); setPos(x.tokens.length - 1) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const p = pos ?? 0
  const layers = r ? [...r.grid.keys()].reverse() : []
  return (
    <div className="space-y-4">
      <ErrorBox error={error} />
      <section className="card space-y-3">
        <div className="flex gap-2">
          <input className="input flex-1" value={text} onChange={(e) => setText(e.target.value)} />
          <button className="btn" disabled={busy || !text.trim()} onClick={run}><Play className="h-4 w-4" />Run</button>
        </div>
        <p className="text-xs text-slate-500">Each layer's hidden state is decoded with the model's final norm and output layer, as if the model stopped there. Each cell shows that layer's top guess for the <i>next</i> token. Row 0 is the raw token embeddings.</p>
        {busy && <Spinner label="Running the model…" />}
      </section>
      {r && (
        <>
          <section className="card overflow-x-auto">
            <table className="font-mono text-[11px]">
              <thead><tr><th className="text-left text-slate-500">layer</th>{r.tokens.map((t, i) => (
                <th key={i} className="px-0.5"><button onClick={() => setPos(i)} className={`rounded px-1 ${i === p ? 'bg-amber-500/30' : ''}`}>{show(t)}</button></th>
              ))}</tr></thead>
              <tbody>{layers.map((l) => (
                <tr key={l}><td className="pr-2 text-slate-500">{l}</td>
                  {r.grid[l].map((c, i) => (
                    <td key={i} className="p-px"><div className={`max-w-20 truncate rounded px-1 ${r.settles_at[i] === l ? 'ring-1 ring-amber-400' : ''}`} style={{ background: blue(c.p) }} title={`${show(c.token)} ${(c.p * 100).toFixed(1)}%`}>{show(c.token)}</div></td>
                  ))}
                </tr>
              ))}</tbody>
            </table>
            <p className="mt-2 text-xs text-slate-500">Outlined cell: the layer from which the final prediction stays the top guess.</p>
          </section>
          <section className="card grid gap-4 md:grid-cols-2">
            <div>
              <h3 className="mb-1 text-sm font-semibold">After “{show(r.tokens[p])}”, final prediction “{show(r.predicted[p])}” settles at layer {r.settles_at[p]} of {r.layers}</h3>
              <div className="space-y-0.5">{r.target.map((t, l) => (
                <div key={l} className="flex items-center gap-2 text-xs"><span className="w-6 text-right text-slate-500">{l}</span>
                  <div className="h-3 flex-1 rounded bg-slate-800"><div className="h-3 rounded bg-indigo-500" style={{ width: `${t.p[p] * 100}%` }} /></div>
                  <span className="w-20 text-slate-400">{(t.p[p] * 100).toFixed(1)}% · #{t.rank[p] + 1}</span></div>
              ))}</div>
            </div>
            {p === r.tokens.length - 1 && (
              <div>
                <h3 className="mb-1 text-sm font-semibold">Top 5 next-token guesses per layer</h3>
                <div className="space-y-0.5 font-mono text-[11px]">{r.last.map((row, l) => (
                  <div key={l} className="flex gap-1"><span className="w-6 text-right text-slate-500">{l}</span>
                    {row.map((c, i) => <span key={i} className="rounded px-1" style={{ background: blue(c.p) }}>{show(c.token)}</span>)}</div>
                )).reverse()}</div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  )
}

function TextShapTab({ classifiers }: { classifiers: string[] }) {
  const [text, setText] = useState('I was charged twice and the app keeps crashing when I open my invoice')
  const [clf, setClf] = useState('builtin')
  const [labels, setLabels] = useState('billing, bug report, praise')
  const [evals, setEvals] = useState(300)
  const [r, setR] = useState<TextShap | null>(null)
  const [cls, setCls] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function run() {
    setBusy(true); setError(null)
    try {
      const x = await api.post<TextShap>('/interp/shap/text', { text, classifier: clf, labels: labels.split(','), max_evals: evals })
      setR(x); setCls(x.classes.indexOf(x.predicted))
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const vals = r ? r.values.map((v) => v[cls]) : []
  const max = Math.max(...vals.map(Math.abs), 1e-6)
  const ranked = r ? r.tokens.map((t, i) => ({ t: t.trim(), v: vals[i] })).filter((x) => x.t).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)) : []
  return (
    <div className="space-y-4">
      <ErrorBox error={error} />
      <section className="card space-y-3">
        <textarea className="input" rows={2} value={text} onChange={(e) => setText(e.target.value)} />
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <label>Classifier <select className="input w-auto" value={clf} onChange={(e) => setClf(e.target.value)}>
            {classifiers.map((c) => <option key={c} value={c}>{c === 'builtin' ? 'Support tickets (sample, logistic regression)' : c === 'zero-shot' ? 'Zero-shot (embedding similarity)' : `Your classifier: ${c.slice(6)}`}</option>)}
          </select></label>
          {clf === 'zero-shot' && <label>Labels <input className="input w-64" value={labels} onChange={(e) => setLabels(e.target.value)} /></label>}
          <label title="More evaluations = more accurate Shapley values, slower">Evaluations <input type="number" className="input w-20" min={50} max={1000} step={50} value={evals} onChange={(e) => setEvals(Number(e.target.value))} /></label>
          <button className="btn" disabled={busy || !text.trim()} onClick={run}><Play className="h-4 w-4" />Explain</button>
          {busy && <Spinner label="Masking words…" />}
        </div>
        <p className="text-xs text-slate-500">SHAP's Partition explainer deletes groups of words, re-runs the classifier, and splits the prediction fairly among the words (Shapley values). The values add up exactly: base rate + sum of word values = predicted probability.</p>
      </section>
      {r && (
        <section className="card space-y-4">
          <div className="flex flex-wrap gap-2">{r.classes.map((c, i) => (
            <button key={c} className={i === cls ? 'btn' : 'btn-ghost'} onClick={() => setCls(i)}>{c} {(r.probs[i] * 100).toFixed(0)}%</button>
          ))}</div>
          <p className="text-lg leading-9">{r.tokens.map((t, i) => (
            <span key={i} className="rounded px-0.5" style={{ background: signed(vals[i], max) }} title={vals[i].toFixed(4)}>{t}</span>
          ))}</p>
          <p className="text-xs text-slate-400">Red pushes toward <b>{r.classes[cls]}</b>, blue pushes away. Base rate {(r.base[cls] * 100).toFixed(1)}% → prediction {(r.probs[cls] * 100).toFixed(1)}% (additivity gap {r.additivity_gap}).</p>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-1">{ranked.slice(0, 10).map((x, i) => (
              <div key={i} className="flex items-center gap-2 text-xs"><span className="w-24 truncate text-right">{x.t}</span>
                <div className="relative h-3 flex-1 rounded bg-slate-800"><div className="absolute top-0 h-3 rounded" style={{ left: x.v >= 0 ? '50%' : `${50 - (Math.abs(x.v) / max) * 50}%`, width: `${(Math.abs(x.v) / max) * 50}%`, background: x.v >= 0 ? '#ef4444' : '#3b82f6' }} /></div>
                <span className="w-14 text-slate-400">{x.v > 0 ? '+' : ''}{(x.v * 100).toFixed(1)}</span></div>
            ))}</div>
            <div>
              <h3 className="mb-1 text-sm font-semibold">Faithfulness check: delete words, re-predict “{r.predicted}”</h3>
              <table className="w-full text-sm"><thead className="text-left text-slate-400"><tr><th>Words deleted</th><th>Top SHAP words</th><th>Random words</th></tr></thead>
                <tbody>{r.deletion.map((d) => (
                  <tr key={d.k} className="border-t border-slate-800"><td>{d.k}</td><td className="text-red-300">{d.shap === null ? '–' : `${(d.shap * 100).toFixed(1)}%`}</td><td>{(d.random * 100).toFixed(1)}%</td></tr>
                ))}</tbody></table>
              <p className="mt-1 text-xs text-slate-500">If the explanation is faithful, deleting the words it credits should hurt the prediction far more than deleting random ones. Started at {(r.probs[r.classes.indexOf(r.predicted)] * 100).toFixed(1)}%.</p>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}

function TabularTab() {
  const [r, setR] = useState<Tab | null>(null)
  const [error, setError] = useState<string | null>(null)
  const pick = (row?: number) => api.get<Tab>(`/interp/shap/tabular${row === undefined ? '' : `?row=${row}`}`).then(setR).catch((e) => setError(e.message))
  useEffect(() => { pick() }, [])
  const max = useMemo(() => r ? Math.max(...Object.values(r.row.shap).map(Math.abs)) : 1, [r])
  if (!r) return error ? <ErrorBox error={error} /> : <Spinner label="Fitting the anomaly detector…" />
  const imp = Math.max(...Object.values(r.importance))
  return (
    <div className="space-y-4">
      <ErrorBox error={error} />
      <p className="text-sm text-slate-400">The Classical ML page's Isolation Forest flags unusual transactions. Its explanation there is the feature with the largest z-score. Here SHAP's TreeExplainer computes each feature's exact share of the anomaly score from the trees themselves.</p>
      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Transactions" value={r.rows} />
        <Stat label="Flagged as anomalies" value={r.flagged.length} />
        <Stat label="z-score and SHAP agree on the main cause" value={`${Math.round(r.agreement * 100)}%`} />
      </div>
      <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
        <section className="card max-h-[28rem] overflow-y-auto">
          <table className="text-sm"><thead className="text-left text-slate-400"><tr><th>Transaction</th><th>Score</th><th>z-score says</th><th>SHAP says</th></tr></thead>
            <tbody>{r.flagged.map((f) => (
              <tr key={f.index} onClick={() => pick(f.index)} className={`cursor-pointer border-t border-slate-800 ${f.index === r.row.index ? 'bg-indigo-900/40' : ''}`}>
                <td className="py-1 pr-2">{f.id}</td><td className="pr-2">{f.score}</td>
                <td className={`pr-2 ${f.z_top !== f.shap_top ? 'text-amber-300' : ''}`}>{f.z_top}</td><td>{f.shap_top}</td>
              </tr>
            ))}</tbody></table>
        </section>
        <section className="card space-y-3">
          <h3 className="font-semibold">{String(r.row.values.transaction_id ?? `Row ${r.row.index}`)} · anomaly score {r.row.score} {r.row.anomaly ? '(flagged)' : ''}</h3>
          {r.features.map((c) => {
            const v = r.row.shap[c]
            return (
              <div key={c} className="flex items-center gap-2 text-sm">
                <span className="w-44 truncate text-right">{c} = <b>{String(r.row.values[c])}</b> <span className="text-xs text-slate-500">(avg {r.means[c]}, z {r.row.z[c]})</span></span>
                <div className="relative h-4 flex-1 rounded bg-slate-800"><div className="absolute top-0 h-4 rounded" style={{ left: v >= 0 ? '50%' : `${50 - (Math.abs(v) / max) * 50}%`, width: `${(Math.abs(v) / max) * 50}%`, background: v >= 0 ? '#ef4444' : '#3b82f6' }} /></div>
                <span className="w-14 text-xs text-slate-400">{v > 0 ? '+' : ''}{v.toFixed(2)}</span>
              </div>
            )
          })}
          <p className="text-xs text-slate-500">Red makes the transaction look more anomalous (shorter isolation path), blue more normal.</p>
          <h3 className="pt-2 text-sm font-semibold">Global importance (mean |SHAP| over all transactions)</h3>
          {Object.entries(r.importance).sort((a, b) => b[1] - a[1]).map(([c, v]) => (
            <div key={c} className="flex items-center gap-2 text-xs"><span className="w-44 text-right">{c}</span>
              <div className="h-3 flex-1 rounded bg-slate-800"><div className="h-3 rounded bg-indigo-500" style={{ width: `${(v / imp) * 100}%` }} /></div><span className="w-12">{v.toFixed(2)}</span></div>
          ))}
        </section>
      </div>
    </div>
  )
}

export default function Interpretability() {
  const [meta, setMeta] = useState<Models | null>(null)
  const [model, setModel] = useState('')
  const [tab, setTab] = useState<'att' | 'lens' | 'text' | 'tab'>('att')
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { api.get<Models>('/interp/models').then((m) => { setMeta(m); setModel(m.default) }).catch((e) => setError(e.message)) }, [])
  return (
    <div className="space-y-6">
      <PageHeader title="Interpretability"
        subtitle="Look inside the models instead of only at their outputs: what a small LLM attends to, what each of its layers would predict, and which words or features drive the Studio's classifiers."
        concepts={['Attention heads', 'Induction heads', 'Logit lens', 'Residual stream', 'Shapley values', 'SHAP', 'Faithfulness']} />
      <ErrorBox error={error} />
      <div className="flex flex-wrap items-center gap-2">
        {([['att', 'Attention'], ['lens', 'Logit lens'], ['text', 'SHAP: text classifiers'], ['tab', 'SHAP: anomaly detector']] as const).map(([t, l]) => (
          <button key={t} className={tab === t ? 'btn' : 'btn-ghost'} onClick={() => setTab(t)}>{l}</button>
        ))}
        {meta && (tab === 'att' || tab === 'lens') && (
          <select className="input ml-auto w-auto" value={model} onChange={(e) => setModel(e.target.value)}>
            {Object.entries(meta.models).map(([id, d]) => <option key={id} value={id}>{d}</option>)}
          </select>
        )}
      </div>
      {meta && tab === 'att' && <AttentionTab key={model} model={model} />}
      {meta && tab === 'lens' && <LensTab key={model} model={model} />}
      {meta && tab === 'text' && <TextShapTab classifiers={meta.classifiers} />}
      {tab === 'tab' && <TabularTab />}
    </div>
  )
}
