import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Bot } from 'lucide-react'
import { api, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, ScoreBar, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Step = { step: string; detail: string; ranking?: { tool: string; score: number }[] }
type AgentResp = { tool: string; answer: string; steps: Step[]; usage?: Usage; items?: { id: string; title: string }[] }
const EXAMPLES = [
  'What is the difference between Chroma and pgvector?',
  'Recommend something to learn about voice agents',
  'calculate 2400 * 0.15 + 99',
  'Is this review positive or negative: the app is slow and keeps crashing',
  'Which is the odd one out: python, java, rust, banana, golang',
]

export default function Agent() {
  const { system } = useSystem()
  const [q, setQ] = useState(EXAMPLES[0])
  const [model, setModel] = useState('')
  const [res, setRes] = useState<AgentResp | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])

  const run = async (query = q) => {
    setQ(query); setBusy(true); setError(null); setRes(null)
    try { setRes(await api.post<AgentResp>('/agent', { query, model })) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const ranking = res?.steps.find((s) => s.ranking)?.ranking

  return (
    <div>
      <PageHeader title="AI Agent" subtitle="An agent that chooses the right tool for each request: knowledge base (RAG), recommender, calculator, sentiment classifier or outlier detector. A semantic router built on embeddings picks the tool, the tool runs, and then the LLM writes the final answer. You can follow each step in the trace."
        concepts={['Agents', 'Tool use', 'Semantic routing', 'Orchestration', 'Towards AGI']} />
      <div className="card mb-4 space-y-3">
        <div className="flex flex-wrap gap-2">{EXAMPLES.map((e) => <button key={e} className="btn-ghost text-xs" onClick={() => run(e)}>{e}</button>)}</div>
        <div className="flex gap-2">
          <input className="input" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} />
          {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
          <button className="btn" disabled={busy} onClick={() => run()}><Bot className="h-4 w-4" />Run</button>
        </div>
        {busy && <Spinner label="Agent working…" />}
        <ErrorBox error={error} />
      </div>
      {res && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          <div className="card xl:col-span-2">
            <div className="mb-2 text-xs text-slate-400">Tool used: <span className="chip text-indigo-300">{res.tool}</span></div>
            <div className="prose-sm text-sm"><ReactMarkdown>{res.answer}</ReactMarkdown></div>
            <UsageBadge usage={res.usage} />
          </div>
          <div className="card space-y-3">
            <h2 className="font-medium">Execution trace</h2>
            {ranking && <div><div className="label">Router scores (cosine similarity)</div>{ranking.map((r) => <ScoreBar key={r.tool} label={r.tool} score={Math.max(r.score, 0)} />)}</div>}
            <ol className="space-y-2 text-sm">{res.steps.map((s, i) => <li key={i} className="rounded-lg border border-slate-800 p-2"><span className="chip mr-2">{s.step}</span>{s.detail}</li>)}</ol>
          </div>
        </div>
      )}
    </div>
  )
}
