import { useEffect, useMemo, useRef, useState } from 'react'
import { BellRing, FileUp, LineChart as LineIcon, Play, Trophy } from 'lucide-react'
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner } from '../components/ui'

type Series = { name: string; dates: string[]; values: number[]; labels?: boolean[]; imputed?: boolean[] }
type Forecast = { model: string; params: Record<string, number>; residual_sd: number; dates: string[]; forecast: number[]; lower: number[]; upper: number[] }
type BtRow = { model: string; mae: number; rmse: number; mape: number | null; smape: number; mase: number | null }
type Backtest = { horizon: number; folds: number; results: BtRow[]; best: string }
type Alert = { start: string; end: string; days: number; peak: string; actual: number; expected: number; z: number; direction: string; severity: string }
type Shift = { date: string; detected: string; direction: string }
type Anoms = { expected: number[]; flags: boolean[]; alerts: Alert[]; level_shifts: Shift[]; score?: { precision: number; recall: number; flagged: number; labelled: number } }

const MODELS: Record<string, string> = {
  naive: 'Naive', seasonal_naive: 'Seasonal naive', holt_winters: 'Holt-Winters', fourier_regression: 'Fourier regression',
}
const axis = { fill: '#64748b', fontSize: 11 }
const tip = { background: '#0f172a', border: '1px solid #334155' }

export default function Forecasting() {
  const [series, setSeries] = useState<Series | null>(null)
  const [custom, setCustom] = useState(false)
  const [model, setModel] = useState('holt_winters')
  const [horizon, setHorizon] = useState(60)
  const [threshold, setThreshold] = useState(3.5)
  const [fc, setFc] = useState<Forecast | null>(null)
  const [bt, setBt] = useState<Backtest | null>(null)
  const [an, setAn] = useState<Anoms | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const body = () => (custom && series ? { series: { dates: series.dates, values: series.values, imputed: series.imputed } } : {})

  const run = async <T,>(label: string, fn: () => Promise<T>) => {
    setBusy(label); setError(null)
    try { return await fn() } catch (e) { setError((e as Error).message) } finally { setBusy('') }
  }
  const loadSample = () => run('Loading sample…', async () => {
    setSeries(await api.get<Series>('/forecast/sample')); setCustom(false); setFc(null); setBt(null); setAn(null)
  })
  const upload = (f: File) => run('Parsing CSV…', async () => {
    const fd = new FormData(); fd.append('file', f)
    setSeries(await api.form<Series>('/forecast/upload', fd)); setCustom(true); setFc(null); setBt(null); setAn(null)
  })
  const doForecast = () => run('Forecasting…', async () => setFc(await api.post<Forecast>('/forecast/run', { ...body(), model, horizon })))
  const doBacktest = () => run('Backtesting 4 folds × 4 models…', async () => setBt(await api.post<Backtest>('/forecast/backtest', { ...body(), horizon: 28, folds: 4 })))
  const doAnoms = () => run('Detecting anomalies…', async () => setAn(await api.post<Anoms>('/forecast/anomalies', { ...body(), threshold })))

  useEffect(() => { void loadSample() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const fcData = useMemo(() => {
    if (!series) return []
    const tail = Math.min(series.values.length, 180)
    const hist = series.dates.slice(-tail).map((d, i) => ({ date: d, actual: series.values[series.values.length - tail + i] }))
    return [...hist, ...(fc?.dates ?? []).map((d, i) => ({ date: d, forecast: fc!.forecast[i], band: [fc!.lower[i], fc!.upper[i]] }))]
  }, [series, fc])
  const anData = useMemo(() => series && an ? series.dates.map((d, i) => ({
    date: d, actual: series.values[i], expected: an.expected[i], flagged: an.flags[i] ? series.values[i] : null,
  })) : [], [series, an])

  return (
    <div>
      <PageHeader title="Time-series Forecasting" subtitle="Forecast a daily metric with four classic models, compare them with a rolling-origin backtest, and raise alerts when actuals break from the expected seasonal pattern. Everything is implemented from scratch with NumPy so each step is inspectable."
        concepts={['Seasonality', 'Holt-Winters', 'Fourier features', 'Prediction intervals', 'Backtesting', 'MASE', 'Robust z-score', 'CUSUM', 'Alerting']} />
      <div className="card mb-4 flex flex-wrap items-center gap-3">
        <button className="btn-ghost" disabled={!!busy} onClick={loadSample}><LineIcon className="h-4 w-4" />Sample: daily orders</button>
        <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={(e) => { if (e.target.files?.[0]) void upload(e.target.files[0]); e.target.value = '' }} />
        <button className="btn-ghost" disabled={!!busy} onClick={() => fileRef.current?.click()}><FileUp className="h-4 w-4" />Upload CSV (date, value)</button>
        {series && <span className="chip">{series.name} · {series.values.length} days</span>}
        {busy && <Spinner label={busy} />}
      </div>
      <ErrorBox error={error} />
      {series && (
        <div className="space-y-4">
          <div className="card">
            <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
              <select className="input max-w-[220px]" value={model} onChange={(e) => setModel(e.target.value)}>
                {Object.entries(MODELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <label className="flex items-center gap-2">Horizon {horizon} days<input type="range" min={7} max={180} value={horizon} onChange={(e) => setHorizon(+e.target.value)} /></label>
              <button className="btn" disabled={!!busy} onClick={doForecast}><Play className="h-4 w-4" />Forecast</button>
              {fc && <span className="text-slate-400">95% interval ±{(1.96 * fc.residual_sd).toFixed(1)} at day 1 · {Object.entries(fc.params).map(([k, v]) => `${k}=${v}`).join(', ')}</span>}
            </div>
            <ResponsiveContainer width="100%" height={340}>
              <ComposedChart data={fcData}>
                <CartesianGrid stroke="#1e293b" />
                <XAxis dataKey="date" tick={axis} minTickGap={40} />
                <YAxis tick={axis} domain={['auto', 'auto']} />
                <Tooltip contentStyle={tip} />
                <Area dataKey="band" stroke="none" fill="#6366f1" fillOpacity={0.2} name="95% interval" />
                <Line dataKey="actual" stroke="#94a3b8" dot={false} strokeWidth={1.5} name="actual" />
                <Line dataKey="forecast" stroke="#818cf8" dot={false} strokeWidth={2} name="forecast" />
                {fc && <ReferenceLine x={series.dates[series.dates.length - 1]} stroke="#475569" strokeDasharray="4 4" />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <div className="card">
              <div className="mb-3 flex items-center gap-2"><h3 className="font-semibold">Backtest</h3>
                <button className="btn-ghost ml-auto" disabled={!!busy} onClick={doBacktest}><Trophy className="h-4 w-4" />Run</button></div>
              <p className="mb-3 text-xs text-slate-400">Train on everything before each cutoff, forecast the next 28 days, repeat for 4 cutoffs. MASE &lt; 1 beats a seasonal-naive forecast made in-sample.</p>
              {bt && (
                <table className="w-full text-sm">
                  <thead className="text-left text-slate-400"><tr><th>Model</th><th>MAE</th><th>sMAPE</th><th>MASE</th></tr></thead>
                  <tbody>{bt.results.map((r) => (
                    <tr key={r.model} className={r.model === bt.best ? 'text-emerald-300' : ''}>
                      <td>{MODELS[r.model]}</td><td>{r.mae.toFixed(1)}</td><td>{r.smape.toFixed(1)}%</td><td>{r.mase?.toFixed(2) ?? '—'}</td>
                    </tr>))}</tbody>
                </table>
              )}
            </div>
            <div className="card xl:col-span-2">
              <div className="mb-3 flex flex-wrap items-center gap-3 text-sm"><h3 className="font-semibold">Anomaly alerts</h3>
                <label className="flex items-center gap-2">z threshold {threshold.toFixed(1)}<input type="range" min={2} max={8} step={0.5} value={threshold} onChange={(e) => setThreshold(+e.target.value)} /></label>
                <button className="btn ml-auto" disabled={!!busy} onClick={doAnoms}><BellRing className="h-4 w-4" />Detect</button>
              </div>
              {an && (
                <>
                  <div className="mb-2 flex flex-wrap gap-2 text-xs">
                    <span className="chip text-red-300">{an.alerts.length} alerts</span>
                    <span className="chip text-amber-300">{an.level_shifts.length} level shift{an.level_shifts.length === 1 ? '' : 's'} (CUSUM)</span>
                    {an.score && <span className="chip">vs injected labels: precision {an.score.precision} · recall {an.score.recall}</span>}
                  </div>
                  <ResponsiveContainer width="100%" height={260}>
                    <ComposedChart data={anData}>
                      <CartesianGrid stroke="#1e293b" />
                      <XAxis dataKey="date" tick={axis} minTickGap={50} />
                      <YAxis tick={axis} domain={['auto', 'auto']} />
                      <Tooltip contentStyle={tip} />
                      <Line dataKey="actual" stroke="#94a3b8" dot={false} strokeWidth={1} />
                      <Line dataKey="expected" stroke="#22c55e" dot={false} strokeWidth={1} strokeDasharray="3 3" />
                      <Scatter dataKey="flagged" fill="#ef4444" name="alert" />
                      {an.level_shifts.map((s) => <ReferenceLine key={s.date} x={s.date} stroke="#f59e0b" strokeDasharray="4 4" />)}
                    </ComposedChart>
                  </ResponsiveContainer>
                  <div className="mt-3 max-h-56 space-y-1 overflow-y-auto text-sm">
                    {an.level_shifts.map((s) => <div key={s.date} className="rounded border border-amber-500/30 px-2 py-1 text-amber-200">Level shift {s.direction} starting {s.date} (detected {s.detected})</div>)}
                    {an.alerts.map((a) => (
                      <div key={a.start} className={`rounded border px-2 py-1 ${a.severity === 'critical' ? 'border-red-500/40 text-red-200' : 'border-slate-700'}`}>
                        <b className="uppercase">{a.severity}</b> {a.direction} {a.start}{a.days > 1 ? ` → ${a.end} (${a.days} days)` : ''}: actual {a.actual}, expected {a.expected}, z={a.z}
                      </div>))}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
