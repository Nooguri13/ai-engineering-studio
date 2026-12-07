import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { CheckCircle2, Plug, Play, Users, XCircle } from 'lucide-react'
import { fmtUSD, streamSSE } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner } from '../components/ui'
import { useSystem } from '../useSystem'

type Obs = { tool: string; arguments: Record<string, unknown>; is_error: boolean; result: unknown }
type AgentEvent = {
  agent: string; summary: string; ms: number; plan?: { tool: string; arguments: unknown }[]; observations?: Obs[]
  mcp?: { request: unknown; response: unknown }[]; draft?: string; feedback?: string; grounding?: number
}
type Done = { answer: string; critique: { approved: boolean; feedback: string; grounding: number; source: string }; revisions: number; calls: number; cost_usd: number; model: string }
type McpTool = { name: string; description: string; inputSchema: { properties: Record<string, { type: string; default?: unknown }>; required: string[] } }

const NODES = ['planner', 'researcher', 'writer', 'critic'] as const
const ROLE: Record<string, string> = {
  planner: 'Breaks the question into MCP tool calls',
  researcher: 'Runs each call over MCP (JSON-RPC)',
  writer: 'Drafts a cited answer from the evidence only',
  critic: 'Checks grounding; approves or sends back',
}
const EXAMPLES = [
  'What is Isolation Forest used for?',
  'calculate 2400 * 0.15 + 99',
  'Recommend something to learn about RAG and explain what RAG is',
  'Which is the odd one out: python, java, rust, banana, golang',
]
const EXAMPLE_ARGS: Record<string, unknown> = {
  search_knowledge_base: { query: 'How does Whisper work?', k: 2 }, calculator: { expression: '(1200 - 200) * 1.08' },
  recommend_courses: { query: 'vector databases', k: 3 }, classify_sentiment: { text: 'The new release is fantastic' },
  find_outlier: { items: ['apple', 'banana', 'cherry', 'kubernetes'] },
}

let rpcId = 0
async function rpc(method: string, params: unknown = {}) {
  const req = { jsonrpc: '2.0', id: ++rpcId, method, params }
  const res = await fetch('/api/mcp', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req) })
  return { req, res: await res.json() }
}

export default function MultiAgent() {
  const { system } = useSystem()
  const [q, setQ] = useState(EXAMPLES[0])
  const [model, setModel] = useState('')
  const [maxRev, setMaxRev] = useState(1)
  const [events, setEvents] = useState<AgentEvent[]>([])
  const [active, setActive] = useState<string | null>(null)
  const [done, setDone] = useState<Done | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [tools, setTools] = useState<McpTool[]>([])
  const [tool, setTool] = useState('calculator')
  const [args, setArgs] = useState(JSON.stringify(EXAMPLE_ARGS.calculator, null, 2))
  const [exchange, setExchange] = useState<{ req: unknown; res: unknown } | null>(null)

  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])
  useEffect(() => {
    rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'studio-inspector', version: '1.0' } })
      .then(() => rpc('tools/list')).then(({ req, res }) => { setTools(res.result.tools); setExchange({ req, res }) })
      .catch((e) => setError((e as Error).message))
  }, [])

  const run = async (question = q) => {
    if (busy) return
    setQ(question); setBusy(true); setError(null); setEvents([]); setDone(null); setActive('planner')
    try {
      await streamSSE('/agents/run', { question, model, max_revisions: maxRev }, (ev, data) => {
        if (ev === 'step') {
          const { node, event } = data as { node: string; event: AgentEvent }
          setEvents((p) => [...p, event])
          const c = event as AgentEvent & { critique?: unknown }
          setActive(node === 'critic' ? (c.summary.includes('sent back') ? 'writer' : null) : NODES[NODES.indexOf(node as typeof NODES[number]) + 1])
        } else if (ev === 'done') setDone(data as Done)
        else if (ev === 'error') setError((data as { detail: string }).detail)
      })
    } catch (e) { setError((e as Error).message) } finally { setBusy(false); setActive(null) }
  }

  const callTool = async () => {
    setError(null)
    let parsed: unknown
    try { parsed = JSON.parse(args) } catch { setError('Arguments must be valid JSON'); return }
    try { setExchange(await rpc('tools/call', { name: tool, arguments: parsed })) } catch (e) { setError((e as Error).message) }
  }
  const visited = new Set(events.map((e) => e.agent))
  const mcpUrl = `${location.origin}/api/mcp`

  return (
    <div className="space-y-4">
      <PageHeader title="Multi-agent + MCP" subtitle="Four specialised agents in a LangGraph state machine: the planner picks tools, the researcher calls them through the Model Context Protocol, the writer drafts a cited answer, and the critic checks it against the evidence and can send it back for a revision. The same tools are served to external MCP clients such as Claude Desktop or Cursor."
        concepts={['Multi-agent systems', 'LangGraph', 'Planner / executor', 'Reflection (critic loop)', 'Model Context Protocol', 'JSON-RPC 2.0', 'Tool schemas']} />
      <ErrorBox error={error} />

      <div className="card space-y-3">
        <div className="flex flex-wrap gap-2">{EXAMPLES.map((e) => <button key={e} className="btn-ghost text-xs" disabled={busy} onClick={() => run(e)}>{e}</button>)}</div>
        <div className="flex flex-wrap gap-2">
          <input className="input min-w-64 flex-1" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} />
          {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
          <label className="flex items-center gap-1 text-sm text-slate-400">Max revisions
            <select className="input w-16" value={maxRev} onChange={(e) => setMaxRev(Number(e.target.value))}>{[0, 1, 2, 3].map((n) => <option key={n}>{n}</option>)}</select></label>
          <button className="btn" disabled={busy || !q.trim()} onClick={() => run()}><Users className="h-4 w-4" />Run agents</button>
        </div>
        <div className="flex flex-wrap items-stretch gap-2 text-sm">
          {NODES.map((n, i) => (
            <div key={n} className="flex items-center gap-2">
              <div className={`w-44 rounded-lg border p-2 transition ${active === n ? 'animate-pulse border-indigo-400 bg-indigo-500/20' : visited.has(n) ? 'border-emerald-700 bg-emerald-950/30' : 'border-slate-700'}`}>
                <div className="font-medium capitalize">{n}</div><div className="text-xs text-slate-400">{ROLE[n]}</div>
              </div>
              {i < NODES.length - 1 && <span className="text-slate-500">→</span>}
            </div>
          ))}
          <span className="self-center text-xs text-slate-500">critic ↺ writer until approved or the revision budget runs out</span>
        </div>
        {busy && <Spinner label={`${active ?? 'agents'} working…`} />}
      </div>

      {(events.length > 0 || done) && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-5">
          <div className="card space-y-2 xl:col-span-3">
            <h2 className="font-medium">Agent conversation</h2>
            <ol className="space-y-2 text-sm">{events.map((e, i) => (
              <li key={i} className="rounded-lg border border-slate-800 p-2">
                <div className="flex items-center gap-2"><span className="chip capitalize text-indigo-300">{e.agent}</span><span className="flex-1">{e.summary}</span><span className="text-xs text-slate-500">{e.ms} ms</span></div>
                {e.observations && <div className="mt-2 space-y-1">{e.observations.map((o, j) => (
                  <details key={j} className="rounded bg-slate-900 p-1.5 text-xs"><summary className={o.is_error ? 'text-red-300' : 'text-slate-300'}>[{j + 1}] {o.tool}({JSON.stringify(o.arguments).slice(0, 90)})</summary>
                    <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap text-slate-400">{JSON.stringify(o.result, null, 2)}</pre></details>
                ))}</div>}
                {e.mcp && <details className="mt-1 text-xs text-slate-400"><summary>{e.mcp.length} JSON-RPC messages</summary><pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(e.mcp, null, 2)}</pre></details>}
                {e.draft && e.agent === 'writer' && <div className="mt-1 whitespace-pre-wrap text-xs text-slate-400">{e.draft.slice(0, 600)}</div>}
                {e.feedback && <div className="mt-1 text-xs text-amber-300">Feedback: {e.feedback}</div>}
              </li>
            ))}</ol>
          </div>
          {done && <div className="card space-y-2 xl:col-span-2">
            <h2 className="flex items-center gap-2 font-medium">{done.critique.approved ? <CheckCircle2 className="h-4 w-4 text-emerald-400" /> : <XCircle className="h-4 w-4 text-amber-400" />}Final answer</h2>
            <div className="prose-sm text-sm"><ReactMarkdown>{done.answer}</ReactMarkdown></div>
            <div className="flex flex-wrap gap-1.5 text-xs">
              <span className="chip">{done.critique.approved ? 'approved' : 'not approved'} by {done.critique.source}</span>
              <span className="chip">grounding {(done.critique.grounding * 100).toFixed(0)}%</span>
              <span className="chip">{done.revisions} revision(s)</span><span className="chip">{done.calls} LLM calls · {fmtUSD(done.cost_usd)}</span>
            </div>
          </div>}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Plug className="h-4 w-4 text-indigo-400" />MCP inspector</h2>
          <p className="text-xs text-slate-400">Calls the Studio's MCP server directly. These {tools.length} tools are the same ones the researcher uses.</p>
          <div className="flex gap-2">
            <select className="input" value={tool} onChange={(e) => { setTool(e.target.value); setArgs(JSON.stringify(EXAMPLE_ARGS[e.target.value] ?? {}, null, 2)) }}>
              {tools.map((t) => <option key={t.name}>{t.name}</option>)}</select>
            <button className="btn" onClick={callTool}><Play className="h-4 w-4" />tools/call</button>
          </div>
          <p className="text-xs text-slate-500">{tools.find((t) => t.name === tool)?.description}</p>
          <textarea className="input h-24 font-mono text-xs" value={args} onChange={(e) => setArgs(e.target.value)} aria-label="Tool arguments (JSON)" />
          {exchange && <pre className="max-h-72 overflow-auto rounded bg-slate-900 p-2 text-xs text-slate-300">{'→ ' + JSON.stringify(exchange.req, null, 2) + '\n← ' + JSON.stringify(exchange.res, null, 2)}</pre>}
        </div>
        <div className="card space-y-2 text-sm">
          <h2 className="font-medium">Connect an MCP client</h2>
          <p className="text-xs text-slate-400">Claude Desktop / Cursor over stdio (run from the repo; uses your local models and knowledge base):</p>
          <pre className="overflow-auto rounded bg-slate-900 p-2 text-xs">{JSON.stringify({ mcpServers: { 'ai-studio': { command: 'backend/.venv/bin/python', args: ['-m', 'app.multiagent.stdio'], cwd: 'backend' } } }, null, 2)}</pre>
          <p className="text-xs text-slate-400">Any Streamable HTTP client (e.g. MCP Inspector):</p>
          <pre className="overflow-auto rounded bg-slate-900 p-2 text-xs">{`npx @modelcontextprotocol/inspector\n# Transport: Streamable HTTP  URL: ${mcpUrl}`}</pre>
          <p className="text-xs text-slate-500">Browser requests from other origins are refused (DNS-rebinding protection). With sign-in on (AUTH_MODE=supabase), HTTP clients must send an <code>Authorization: Bearer &lt;access token&gt;</code> header; the stdio server runs as the shared workspace.</p>
        </div>
      </div>
    </div>
  )
}
