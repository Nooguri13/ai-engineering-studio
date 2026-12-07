import { useEffect, useState } from 'react'
import { Cpu, Gauge, Play, Zap } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type ERow = { variant: string; note: string; size_mb: number; p50_ms: number; throughput: number; fidelity: number; accuracy: number; speedup: number; compression: number }
type ERes = { model: string; batch: number; runs: number; threads: number; export_s: number; task: string; rows: ERow[] }
type LRow = { variant: string; size_mb: number; perplexity: number; tokens_per_s: number; ppl_increase_pct: number; speedup: number; sample: string }
type LRes = { model: string; new_tokens: number; threads: number; eval_text: string; rows: LRow[] }
type Mem = Record<string, { weights_gb: number; kv_cache_gb: number; total_gb: number }>
type Info = { embedding: ERes | null; llm: LRes | null; cpus: number; llm_enabled: boolean; llm_model: string }

const PRESETS: Record<string, { params_b: number; layers: number; kv_heads: number; head_dim: number }> = {
  'Llama 3.1 8B': { params_b: 8, layers: 32, kv_heads: 8, head_dim: 128 },
  'Qwen2.5 0.5B': { params_b: 0.5, layers: 24, kv_heads: 2, head_dim: 64 },
  'Mistral 7B': { params_b: 7.2, layers: 32, kv_heads: 8, head_dim: 128 },
  'Llama 3.1 70B': { params_b: 70, layers: 80, kv_heads: 8, head_dim: 128 },
}

export default function Optimization() {
  const [info, setInfo] = useState<Info | null>(null)
  const [emb, setEmb] = useState<ERes | null>(null)
  const [llm, setLlm] = useState<LRes | null>(null)
  const [batch, setBatch] = useState(32)
  const [threads, setThreads] = useState(4)
  const [preset, setPreset] = useState('Llama 3.1 8B')
  const [context, setContext] = useState(8192)
  const [mem, setMem] = useState<Mem | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.get<Info>('/optimize/results').then((r) => { setInfo(r); setEmb(r.embedding); setLlm(r.llm); setThreads(Math.min(4, r.cpus)) })
      .catch((e) => setError((e as Error).message))
  }, [])
  useEffect(() => {
    api.post<Mem>('/optimize/memory', { ...PRESETS[preset], context }).then(setMem).catch((e) => setError((e as Error).message))
  }, [preset, context])

  const run = async (label: string, fn: () => Promise<void>) => {
    if (busy) return
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const runEmb = () => run('Benchmarking 5 embedding variants (first run exports ONNX)…', async () => setEmb(await api.post<ERes>('/optimize/embedding', { batch, threads, runs: 5 })))
  const runLlm = () => run('Benchmarking 4 LLM variants (~15 s)…', async () => setLlm(await api.post<LRes>('/optimize/llm', { threads })))
  const best = emb ? [...emb.rows].filter((r) => r.accuracy >= emb.rows[0].accuracy - 0.02).sort((a, b) => a.p50_ms - b.p50_ms)[0] : null

  return (
    <div className="space-y-6">
      <PageHeader title="Model Optimization Lab" subtitle="Quantize real models on this CPU and measure what you trade: size and speed against fidelity and task accuracy."
        concepts={['fp32 / bf16', 'int8 dynamic quantization', '4-bit weight-only (GPTQ/AWQ-style)', 'ONNX export', 'ONNX Runtime', 'Perplexity', 'KV cache']} />
      <ErrorBox error={error} />
      {busy && <Spinner label={busy} />}

      <section className="card space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <h2 className="mr-auto flex items-center gap-2 font-semibold"><Zap className="h-4 w-4 text-indigo-400" />Embedding model: speed vs accuracy</h2>
          <label className="text-sm">Batch <input type="number" className="input w-20" min={1} max={128} value={batch} onChange={(e) => setBatch(Number(e.target.value))} /></label>
          <label className="text-sm">Threads <input type="number" className="input w-16" min={1} max={info?.cpus ?? 8} value={threads} onChange={(e) => setThreads(Number(e.target.value))} /></label>
          <button className="btn" disabled={!!busy} onClick={runEmb}><Play className="h-4 w-4" />Run benchmark</button>
        </div>
        {emb && (
          <>
            <p className="text-xs text-slate-400">{emb.model} · batch {emb.batch} · {emb.threads} threads · median of {emb.runs} runs · accuracy = {emb.task} · fidelity = mean cosine to fp32 embeddings</p>
            {best && <div className="grid gap-3 sm:grid-cols-3">
              <Stat label="Fastest within 2 pts of fp32 accuracy" value={best.variant} icon={<Gauge className="h-4 w-4" />} />
              <Stat label="Speedup / compression" value={`${best.speedup}× / ${best.compression}×`} />
              <Stat label="Accuracy (fp32 → best)" value={`${(emb.rows[0].accuracy * 100).toFixed(1)}% → ${(best.accuracy * 100).toFixed(1)}%`} />
            </div>}
            <div className="overflow-x-auto"><table className="w-full text-sm">
              <thead className="text-left text-slate-400"><tr><th>Variant</th><th>Size MB</th><th>p50 ms</th><th>Texts/s</th><th>Speedup</th><th>Compression</th><th>Fidelity</th><th>Accuracy</th></tr></thead>
              <tbody>{emb.rows.map((r) => (
                <tr key={r.variant} className="border-t border-slate-800"><td className="py-1.5">{r.variant}<div className="text-xs text-slate-500">{r.note}</div></td>
                  <td>{r.size_mb}</td><td>{r.p50_ms}</td><td>{r.throughput}</td><td>{r.speedup}×</td><td>{r.compression}×</td><td>{r.fidelity.toFixed(3)}</td><td>{(r.accuracy * 100).toFixed(1)}%</td></tr>
              ))}</tbody>
            </table></div>
            <div className="h-64"><ResponsiveContainer>
              <ScatterChart margin={{ left: 10, right: 20, bottom: 20 }}>
                <CartesianGrid stroke="#1e293b" />
                <XAxis type="number" dataKey="p50_ms" name="Latency" unit=" ms" stroke="#94a3b8" label={{ value: 'latency (lower is better)', position: 'bottom', fill: '#94a3b8', fontSize: 12 }} />
                <YAxis type="number" dataKey="fidelity" name="Fidelity" domain={['auto', 1]} stroke="#94a3b8" />
                <ZAxis type="number" dataKey="size_mb" range={[60, 400]} name="Size" unit=" MB" />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ background: '#0f172a', border: '1px solid #334155' }}
                  formatter={(v, n) => [String(v), String(n)]} labelFormatter={() => ''} />
                <Scatter data={emb.rows} fill="#818cf8" />
              </ScatterChart>
            </ResponsiveContainer></div>
          </>
        )}
        {!emb && !busy && <p className="text-sm text-slate-400">Runs fp32, int8 dynamic, simulated int4, ONNX Runtime fp32 and ONNX Runtime int8 on the local MiniLM encoder.</p>}
      </section>

      <section className="card space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <h2 className="mr-auto flex items-center gap-2 font-semibold"><Cpu className="h-4 w-4 text-indigo-400" />Small LLM: perplexity vs tokens/s</h2>
          <button className="btn" disabled={!!busy || info?.llm_enabled === false} onClick={runLlm}><Play className="h-4 w-4" />Run on {info?.llm_model.split('/')[1] ?? 'LLM'}</button>
        </div>
        {info?.llm_enabled === false && <p className="text-sm text-amber-300">Local LLMs are disabled on this server (ENABLE_LOCAL_LLM=false).</p>}
        {llm && (
          <>
            <p className="text-xs text-slate-400">{llm.model} · {llm.new_tokens} greedy tokens · perplexity on {llm.eval_text}</p>
            <div className="overflow-x-auto"><table className="w-full text-sm">
              <thead className="text-left text-slate-400"><tr><th>Variant</th><th>Size MB</th><th>Perplexity</th><th>Δ ppl</th><th>Tokens/s</th><th>Speedup</th><th>Sample answer</th></tr></thead>
              <tbody>{llm.rows.map((r) => (
                <tr key={r.variant} className="border-t border-slate-800 align-top"><td className="py-1.5">{r.variant}</td><td>{r.size_mb}</td><td>{r.perplexity}</td>
                  <td className={r.ppl_increase_pct > 10 ? 'text-amber-300' : ''}>{r.ppl_increase_pct > 0 ? '+' : ''}{r.ppl_increase_pct}%</td><td>{r.tokens_per_s}</td><td>{r.speedup}×</td>
                  <td className="max-w-md text-xs text-slate-400">{r.sample}</td></tr>
              ))}</tbody>
            </table></div>
          </>
        )}
      </section>

      <section className="card space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <h2 className="mr-auto font-semibold">Serving memory planner</h2>
          <select className="input w-auto" value={preset} onChange={(e) => setPreset(e.target.value)}>{Object.keys(PRESETS).map((p) => <option key={p}>{p}</option>)}</select>
          <label className="text-sm">Context <select className="input w-auto" value={context} onChange={(e) => setContext(Number(e.target.value))}>
            {[2048, 8192, 32768, 131072].map((c) => <option key={c} value={c}>{c.toLocaleString()}</option>)}</select></label>
        </div>
        {mem && <div className="h-56"><ResponsiveContainer>
          <BarChart data={Object.entries(mem).map(([bits, m]) => ({ bits: `${bits}-bit`, ...m }))} margin={{ left: 10 }}>
            <CartesianGrid stroke="#1e293b" /><XAxis dataKey="bits" stroke="#94a3b8" /><YAxis unit=" GB" stroke="#94a3b8" />
            <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
            <Bar dataKey="weights_gb" stackId="a" fill="#818cf8" name="weights" /><Bar dataKey="kv_cache_gb" stackId="a" fill="#f59e0b" name="KV cache (fp16)" />
          </BarChart>
        </ResponsiveContainer></div>}
        <p className="text-xs text-slate-400">Weights shrink with bits; the KV cache grows with context and batch and is unaffected by weight quantization. Totals add ~10% runtime overhead.</p>
      </section>
    </div>
  )
}
