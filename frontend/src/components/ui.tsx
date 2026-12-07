import type { ReactNode } from 'react'
import { Loader2 } from 'lucide-react'
import type { ModelInfo, Usage } from '../api'
import { fmtUSD } from '../api'

export function PageHeader({ title, subtitle, concepts }: { title: string; subtitle: string; concepts: string[] }) {
  return (
    <div className="mb-6">
      <h1 className="text-2xl font-semibold">{title}</h1>
      <p className="mt-1 max-w-3xl text-sm text-slate-400">{subtitle}</p>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {concepts.map((c) => <span key={c} className="chip border border-indigo-500/30 bg-indigo-500/10 text-indigo-300">{c}</span>)}
      </div>
    </div>
  )
}

export function Spinner({ label }: { label?: string }) {
  return <span className="inline-flex items-center gap-2 text-sm text-slate-400"><Loader2 className="h-4 w-4 animate-spin" />{label}</span>
}

export function ErrorBox({ error }: { error: string | null }) {
  if (!error) return null
  return <div className="rounded-lg border border-red-800 bg-red-950/50 p-3 text-sm text-red-300">{error}</div>
}

export function UsageBadge({ usage }: { usage?: Partial<Usage> | null }) {
  if (!usage || usage.latency_ms === undefined) return null
  return (
    <div className="mt-2 flex flex-wrap gap-1.5 text-xs">
      <span className="chip">{usage.model}</span>
      <span className="chip">{usage.input_tokens} in / {usage.output_tokens} out tokens</span>
      <span className="chip">{(usage.latency_ms / 1000).toFixed(2)}s</span>
      <span className="chip text-emerald-300">{fmtUSD(usage.cost_usd ?? 0)}</span>
    </div>
  )
}

export function ModelSelect({ models, value, onChange }: { models: ModelInfo[]; value: string; onChange: (v: string) => void }) {
  return (
    <select className="input max-w-xs" value={value} onChange={(e) => onChange(e.target.value)}>
      {models.map((m) => <option key={m.id} value={m.id}>{m.provider} · {m.name}</option>)}
    </select>
  )
}

export function Stat({ label, value, icon }: { label: string; value: ReactNode; icon?: ReactNode }) {
  return (
    <div className="card flex items-center gap-4">
      {icon && <div className="rounded-lg bg-indigo-500/15 p-2.5 text-indigo-300">{icon}</div>}
      <div>
        <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
        <div className="text-xl font-semibold">{value}</div>
      </div>
    </div>
  )
}

export function ScoreBar({ label, score }: { label: string; score: number }) {
  return (
    <div className="mb-1.5">
      <div className="flex justify-between text-xs"><span>{label}</span><span className="text-slate-400">{(score * 100).toFixed(1)}%</span></div>
      <div className="h-1.5 rounded bg-slate-800"><div className="h-1.5 rounded bg-indigo-500" style={{ width: `${Math.max(score * 100, 1)}%` }} /></div>
    </div>
  )
}
