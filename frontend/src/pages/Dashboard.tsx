import { useEffect, useState } from 'react'
import { Activity, Coins, Cpu, Database } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtUSD } from '../api'
import { PageHeader, Stat } from '../components/ui'
import { useSystem } from '../useSystem'

type UsageResp = {
  total_calls: number; total_cost_usd: number; total_tokens: number
  by_feature: { feature: string; calls: number; cost_usd: number; tokens: number; avg_latency_ms: number }[]
  recent: { ts: number; feature: string; model: string; provider: string; latency_ms: number; cost_usd: number; input_tokens: number; output_tokens: number }[]
}

const ARCH = [
  ['Frontend', 'React + TypeScript + Tailwind, streaming SSE chat, MediaRecorder audio, Recharts'],
  ['Backend', 'FastAPI (Python), Pydantic, async endpoints, OpenAPI docs at /docs'],
  ['LLM Gateway', 'OpenAI API · OpenAI-compatible open-source APIs (Ollama/Groq/vLLM) · local Hugging Face models'],
  ['Embeddings', 'sentence-transformers (all-MiniLM-L6-v2) or OpenAI text-embedding-3-small'],
  ['Vector DB', 'ChromaDB (local, HNSW cosine) or Supabase Postgres + pgvector'],
  ['Orchestration', 'LangChain text splitters & prompt templates, semantic tool router agent'],
  ['Audio', 'faster-whisper / OpenAI Whisper (STT), MMS-TTS VITS / OpenAI TTS, PyAV signal analysis'],
  ['Classical ML', 'scikit-learn: logistic regression on embeddings, Isolation Forest, hybrid recommender'],
  ['Storage', 'SQLite by default, MongoDB when MONGODB_URI is set (usage logs, interactions)'],
]

export default function Dashboard() {
  const { system } = useSystem()
  const [usage, setUsage] = useState<UsageResp | null>(null)
  useEffect(() => { api.get<UsageResp>('/costs/usage').then(setUsage).catch(() => {}) }, [])

  return (
    <div>
      <PageHeader title="AI Engineering Studio" subtitle="A full-stack platform that combines generative AI, retrieval, speech, and classical machine learning, with production concerns like cost and latency tracking built in."
        concepts={['Full-stack', 'LLMs', 'RAG', 'Vector DB', 'Embeddings', 'Speech', 'ML', 'Cost tracking']} />
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <Stat label="AI calls" value={usage?.total_calls ?? '—'} icon={<Activity className="h-5 w-5" />} />
        <Stat label="Tokens processed" value={usage?.total_tokens.toLocaleString() ?? '—'} icon={<Cpu className="h-5 w-5" />} />
        <Stat label="Total API spend" value={usage ? fmtUSD(usage.total_cost_usd) : '—'} icon={<Coins className="h-5 w-5" />} />
        <Stat label="Vector chunks" value={system?.vector_store.chunks ?? '—'} icon={<Database className="h-5 w-5" />} />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="card">
          <h2 className="mb-3 font-medium">Calls and latency by feature</h2>
          {usage && usage.by_feature.length ? (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={usage.by_feature}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis yAxisId="l" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis yAxisId="r" orientation="right" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
                <Bar yAxisId="l" dataKey="calls" fill="#6366f1" isAnimationActive={false} />
                <Bar yAxisId="r" dataKey="avg_latency_ms" fill="#22d3ee" name="avg latency (ms)" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="text-sm text-slate-400">No usage yet. Try the RAG Knowledge Base or Voice Assistant.</p>}
        </div>
        <div className="card">
          <h2 className="mb-3 font-medium">Active configuration</h2>
          {system && (
            <div className="space-y-2 text-sm">
              <div><span className="text-slate-400">Default LLM:</span> {system.default_model}</div>
              <div><span className="text-slate-400">Embeddings:</span> {system.embedding.model} ({system.embedding.provider})</div>
              <div><span className="text-slate-400">Vector store:</span> {system.vector_store.backend}</div>
              <div><span className="text-slate-400">Event storage:</span> {system.storage}</div>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {Object.entries(system.integrations).map(([k, v]) => (
                  <span key={k} className={`chip ${v ? 'text-emerald-300' : 'text-slate-500'}`}>{v ? '●' : '○'} {k}</span>
                ))}
              </div>
              <p className="pt-2 text-xs text-slate-500">Add keys in backend/.env to enable OpenAI, an open-source API, Supabase or MongoDB.</p>
            </div>
          )}
        </div>
      </div>

      <div className="card mt-6">
        <h2 className="mb-3 font-medium">Architecture</h2>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
          {ARCH.map(([k, v]) => (
            <div key={k} className="rounded-lg border border-slate-800 p-3">
              <div className="text-sm font-medium text-indigo-300">{k}</div>
              <div className="mt-1 text-xs text-slate-400">{v}</div>
            </div>
          ))}
        </div>
      </div>

      {usage && usage.recent.length > 0 && (
        <div className="card mt-6 overflow-x-auto">
          <h2 className="mb-3 font-medium">Recent AI calls</h2>
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase text-slate-400"><tr><th className="py-1">Time</th><th>Feature</th><th>Model</th><th>Tokens</th><th>Latency</th><th>Cost</th></tr></thead>
            <tbody>
              {usage.recent.slice(0, 12).map((r, i) => (
                <tr key={i} className="border-t border-slate-800">
                  <td className="py-1.5 text-slate-400">{new Date(r.ts * 1000).toLocaleTimeString()}</td>
                  <td>{r.feature}</td><td className="text-slate-300">{r.model}</td>
                  <td>{r.input_tokens + r.output_tokens}</td><td>{(r.latency_ms / 1000).toFixed(2)}s</td><td>{fmtUSD(r.cost_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
