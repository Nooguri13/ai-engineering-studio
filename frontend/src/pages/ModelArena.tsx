import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Swords } from 'lucide-react'
import { api, type Usage } from '../api'
import { ErrorBox, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Result = Usage & { text?: string; error?: string }

export default function ModelArena() {
  const { system } = useSystem()
  const [selected, setSelected] = useState<string[]>([])
  const [prompt, setPrompt] = useState('Explain the difference between fine-tuning and RAG in 3 bullet points.')
  const [results, setResults] = useState<Result[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { if (system && !selected.length) setSelected(system.models.map((m) => m.id)) }, [system, selected.length])

  const run = async () => {
    setBusy(true); setError(null); setResults([])
    try { setResults((await api.post<{ results: Result[] }>('/llm/compare', { prompt, models: selected })).results) }
    catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div>
      <PageHeader title="Model Arena" subtitle="Send the same prompt to several models in parallel: closed models like OpenAI, open-source models served through an API, and local Hugging Face models. Compare answer quality, speed, token usage and cost side by side."
        concepts={['Multiple models', 'OpenAI API', 'Open-source LLMs', 'Hugging Face', 'Latency vs cost', 'Model selection']} />
      <div className="card mb-4 space-y-3">
        <div className="flex flex-wrap gap-2">
          {system?.models.map((m) => (
            <label key={m.id} className={`chip cursor-pointer gap-1.5 px-3 py-1 ${selected.includes(m.id) ? 'bg-indigo-600/30 text-indigo-200' : ''}`} title={m.description}>
              <input type="checkbox" className="accent-indigo-500" checked={selected.includes(m.id)} onChange={(e) => setSelected((s) => e.target.checked ? [...s, m.id] : s.filter((x) => x !== m.id))} />
              {m.provider} · {m.name}
            </label>
          ))}
        </div>
        <textarea className="input h-20" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <button className="btn" disabled={busy || !selected.length || !prompt.trim()} onClick={run}><Swords className="h-4 w-4" />Compare</button>
        {busy && <Spinner label="Running models in parallel…" />}
        <ErrorBox error={error} />
        {system && !system.integrations.openai && <p className="text-xs text-slate-500">Tip: set OPENAI_API_KEY (and/or OSS_API_BASE_URL for Ollama or Groq) in backend/.env to add more contenders.</p>}
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2 2xl:grid-cols-3">
        {results.map((r) => (
          <div key={r.model} className="card">
            <div className="mb-2 text-sm font-medium text-indigo-300">{r.model}</div>
            {r.error ? <ErrorBox error={r.error} /> : <><div className="prose-sm text-sm"><ReactMarkdown>{r.text ?? ''}</ReactMarkdown></div><UsageBadge usage={r} /></>}
          </div>
        ))}
      </div>
    </div>
  )
}
