import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { BookOpen, FileUp, Send, Trash2 } from 'lucide-react'
import { api, streamSSE, type Hit, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Doc = { doc_id: string; source: string; category: string; chunks: number }
type Msg = { role: 'user' | 'assistant'; content: string; sources?: Hit[]; usage?: Usage }

export default function KnowledgeBase() {
  const { system, refresh } = useSystem()
  const [docs, setDocs] = useState<Doc[]>([])
  const [model, setModel] = useState('')
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [paste, setPaste] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)
  const endRef = useRef<HTMLDivElement>(null)

  const load = () => api.get<{ documents: Doc[] }>('/rag/documents').then((r) => setDocs(r.documents))
  useEffect(() => { load() }, [])
  useEffect(() => { if (system && !model) setModel(system.default_model) }, [system, model])
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [msgs])

  const run = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label); setError(null)
    try { await fn(); await load(); refresh() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }

  const upload = (files: FileList | null) => {
    if (!files?.length) return
    const fd = new FormData()
    Array.from(files).forEach((f) => fd.append('files', f))
    run('Embedding documents…', () => api.form('/rag/upload', fd))
  }

  const ask = async () => {
    const q = input.trim()
    if (!q || busy) return
    const history = msgs.map(({ role, content }) => ({ role, content }))
    setMsgs((m) => [...m, { role: 'user', content: q }, { role: 'assistant', content: '' }])
    setInput(''); setBusy('Thinking…'); setError(null)
    const patch = (fn: (m: Msg) => Msg) => setMsgs((all) => [...all.slice(0, -1), fn(all[all.length - 1])])
    try {
      await streamSSE('/rag/chat', { question: q, model, history }, (ev, data) => {
        if (ev === 'sources') patch((m) => ({ ...m, sources: data as Hit[] }))
        if (ev === 'token') patch((m) => ({ ...m, content: m.content + (data as string) }))
        if (ev === 'error') setError(data as string)
        if (ev === 'done') patch((m) => ({ ...m, usage: data as Usage }))
      })
    } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }

  return (
    <div>
      <PageHeader title="RAG Knowledge Base" subtitle="Upload documents. They are chunked with LangChain, embedded with a pre-trained model, and stored in a vector database. When you ask a question, the most similar chunks are retrieved and the LLM writes an answer with citations, streamed token by token."
        concepts={['RAG', 'Embeddings', 'ChromaDB / pgvector', 'LangChain', 'Chunking', 'Streaming (SSE)', 'Prompt templates', 'Auto-classification']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="space-y-4">
          <div className="card space-y-3">
            <h2 className="font-medium">Documents</h2>
            <input ref={fileRef} type="file" multiple accept=".pdf,.txt,.md" className="hidden" onChange={(e) => upload(e.target.files)} />
            <div className="flex flex-wrap gap-2">
              <button className="btn" disabled={!!busy} onClick={() => fileRef.current?.click()}><FileUp className="h-4 w-4" />Upload PDF/TXT/MD</button>
              <button className="btn-ghost" disabled={!!busy} onClick={() => run('Loading samples…', () => api.post('/rag/load-samples'))}><BookOpen className="h-4 w-4" />Load sample AI docs</button>
            </div>
            <textarea className="input h-20" placeholder="…or paste text here" value={paste} onChange={(e) => setPaste(e.target.value)} />
            <button className="btn-ghost" disabled={!paste.trim() || !!busy} onClick={() => run('Embedding…', async () => { await api.post('/rag/text', { text: paste, source: 'pasted-text' }); setPaste('') })}>Add text</button>
            <ul className="space-y-1.5">
              {docs.map((d) => (
                <li key={d.doc_id} className="flex items-center justify-between rounded-lg border border-slate-800 px-3 py-2 text-sm">
                  <div className="min-w-0">
                    <div className="truncate">{d.source}</div>
                    <div className="text-xs text-slate-500">{d.chunks} chunks · {d.category}</div>
                  </div>
                  <button className="text-slate-500 hover:text-red-400" onClick={() => run('Deleting…', () => api.del(`/rag/documents/${d.doc_id}`))}><Trash2 className="h-4 w-4" /></button>
                </li>
              ))}
              {!docs.length && <li className="text-sm text-slate-500">No documents yet.</li>}
            </ul>
          </div>
        </div>

        <div className="card flex min-h-[600px] flex-col xl:col-span-2">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="font-medium">Chat with your documents</h2>
            {system && <ModelSelect models={system.models} value={model} onChange={setModel} />}
          </div>
          <div className="flex-1 space-y-4 overflow-y-auto pr-1">
            {!msgs.length && <p className="text-sm text-slate-500">Try asking: "What is RAG and which vector databases can I use?" or "How does Isolation Forest detect anomalies?"</p>}
            {msgs.map((m, i) => (
              <div key={i} className={m.role === 'user' ? 'ml-auto max-w-[80%] rounded-xl bg-indigo-600/30 px-4 py-2 text-sm' : 'max-w-[95%] text-sm'}>
                {m.role === 'assistant' ? (
                  <>
                    <div className="prose-sm"><ReactMarkdown>{m.content || '…'}</ReactMarkdown></div>
                    <UsageBadge usage={m.usage} />
                    {m.sources && m.sources.length > 0 && (
                      <details className="mt-2 text-xs text-slate-400">
                        <summary className="cursor-pointer">{m.sources.length} retrieved chunks</summary>
                        <div className="mt-2 space-y-2">
                          {m.sources.map((s, j) => (
                            <div key={s.id} className="rounded-lg border border-slate-800 p-2">
                              <div className="mb-1 flex justify-between"><span className="text-indigo-300">[{j + 1}] {s.metadata.source}</span><span>similarity {s.score.toFixed(3)}</span></div>
                              <div className="line-clamp-3 text-slate-400">{s.text}</div>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </>
                ) : m.content}
              </div>
            ))}
            <div ref={endRef} />
          </div>
          <ErrorBox error={error} />
          {busy && <div className="py-2"><Spinner label={busy} /></div>}
          <div className="mt-3 flex gap-2">
            <input className="input" placeholder="Ask a question about your documents…" value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && ask()} />
            <button className="btn" disabled={!!busy || !input.trim()} onClick={ask}><Send className="h-4 w-4" /></button>
          </div>
        </div>
      </div>
    </div>
  )
}
