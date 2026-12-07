import { useEffect, useState } from 'react'
import { Play } from 'lucide-react'
import { api, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Strategy = { id: string; description: string; system: string; template: string }
const EXAMPLES: Record<string, string> = {
  'zero-shot': 'What is a vector database?',
  'few-shot': 'The new update broke everything and support never replied.',
  'chain-of-thought': 'A model costs $0.15 per 1M input tokens. I send 2,000 requests a day with 1,500 tokens each. What is my monthly input cost?',
  role: 'What are embeddings?',
  'structured-json': 'OpenAI released a faster, cheaper model and developers are excited about the lower prices.',
}

export default function PromptLab() {
  const { system } = useSystem()
  const [strategies, setStrategies] = useState<Strategy[]>([])
  const [sid, setSid] = useState('zero-shot')
  const [input, setInput] = useState(EXAMPLES['zero-shot'])
  const [sys, setSys] = useState('')
  const [temp, setTemp] = useState(0.3)
  const [model, setModel] = useState('')
  const [out, setOut] = useState<(Usage & { text: string; rendered_messages: { role: string; content: string }[] }) | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { api.get<{ strategies: Strategy[] }>('/llm/prompt-strategies').then((r) => { setStrategies(r.strategies); setSys(r.strategies[0].system) }) }, [])
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])
  const st = strategies.find((s) => s.id === sid)

  const pick = (id: string) => { setSid(id); setInput(EXAMPLES[id] ?? ''); setSys(strategies.find((s) => s.id === id)?.system ?? '') }
  const run = async () => {
    setBusy(true); setError(null)
    try { setOut(await api.post('/llm/prompt', { strategy: sid, input, model, system: sys, temperature: temp })) }
    catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div>
      <PageHeader title="Prompt Lab" subtitle="Try out prompt engineering techniques: zero-shot, few-shot, chain-of-thought, role prompting and structured JSON output. You can see the exact messages sent to the model and adjust the temperature."
        concepts={['Prompt engineering', 'Few-shot', 'Chain-of-thought', 'System prompts', 'Temperature', 'Structured output']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <div className="flex flex-wrap gap-2">
            {strategies.map((s) => <button key={s.id} onClick={() => pick(s.id)} className={sid === s.id ? 'btn' : 'btn-ghost'}>{s.id}</button>)}
          </div>
          {st && <p className="text-sm text-slate-400">{st.description}</p>}
          <div><label className="label">System prompt</label><textarea className="input h-16" value={sys} onChange={(e) => setSys(e.target.value)} /></div>
          {st && <div><label className="label">Template</label><pre className="whitespace-pre-wrap rounded-lg bg-slate-950 p-2 text-xs text-slate-400">{st.template}</pre></div>}
          <div><label className="label">Input</label><textarea className="input h-20" value={input} onChange={(e) => setInput(e.target.value)} /></div>
          <div className="flex flex-wrap items-center gap-4">
            {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
            <label className="flex items-center gap-2 text-sm">Temperature {temp.toFixed(1)}<input type="range" min={0} max={1.5} step={0.1} value={temp} onChange={(e) => setTemp(+e.target.value)} /></label>
          </div>
          <button className="btn" disabled={busy || !input.trim()} onClick={run}><Play className="h-4 w-4" />Run prompt</button>
          {busy && <Spinner label="Generating…" />}
          <ErrorBox error={error} />
        </div>
        <div className="card space-y-3">
          <h2 className="font-medium">Output</h2>
          {out ? (
            <>
              <pre className="whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-sm">{out.text}</pre>
              <UsageBadge usage={out} />
              <details className="text-xs text-slate-400"><summary className="cursor-pointer">Rendered messages</summary>
                {out.rendered_messages.map((m, i) => <div key={i} className="mt-2"><span className="text-indigo-300">{m.role}:</span><pre className="whitespace-pre-wrap">{m.content}</pre></div>)}
              </details>
            </>
          ) : <p className="text-sm text-slate-500">Run a prompt to see the output.</p>}
        </div>
      </div>
    </div>
  )
}
