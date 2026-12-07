import { useCallback, useEffect, useState } from 'react'
import { Download, FileText, Highlighter, Puzzle, Sparkles, Trash2 } from 'lucide-react'
import { api, type ModelInfo, type Usage } from '../api'
import { accessToken } from '../auth'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'

type Clip = { doc_id: string; source: string; url: string; title: string; kind: 'page' | 'selection' | 'summary'; chunks: number; category: string }
type Summary = { summary: string; strategy: 'stuff' | 'map_reduce'; chunks: number; truncated: boolean; usage: Usage; saved: string | null }
const KIND = { page: FileText, selection: Highlighter, summary: Sparkles }

const STEPS = [
  'Download the extension and unzip it.',
  'Open chrome://extensions and turn on Developer mode (top right).',
  'Click "Load unpacked" and pick the unzipped ai-studio-clipper folder.',
  'Pin "AI Studio Clipper", open any article and click the icon (or press Alt+Shift+S). Right-click selected text to save just that part.',
]

export default function BrowserExtension() {
  const [clips, setClips] = useState<Clip[]>([])
  const [models, setModels] = useState<ModelInfo[]>([])
  const [form, setForm] = useState({ url: '', title: '', text: '', style: 'tldr', model: '' })
  const [summary, setSummary] = useState<Summary | null>(null)
  const [status, setStatus] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(() => { api.get<{ clips: Clip[] }>('/clipper/clips').then((r) => setClips(r.clips)).catch(() => {}) }, [])
  useEffect(() => {
    load()
    api.get<{ models: ModelInfo[] }>('/llm/models').then((r) => setModels(r.models)).catch(() => {})
  }, [load])

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null); setStatus(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const save = () => run('Saving', async () => {
    const r = await api.post<{ chunks: number; category: string; replaced: number; redactions: number }>('/clipper/page', form)
    setStatus(`Saved ${r.chunks} chunks (${r.category})${r.replaced ? ', replaced the earlier copy' : ''}${r.redactions ? `, ${r.redactions} PII items redacted` : ''}.`)
    load()
  })
  const summarize = (saveIt: boolean) => run('Summarizing', async () => {
    setSummary(await api.post<Summary>('/clipper/summarize', { ...form, model: form.model || null, save: saveIt }))
    if (saveIt) load()
  })
  const ready = !busy && !!form.text.trim() && /^https?:\/\/\S+$/.test(form.url)
  const remove = async (id: string) => { await api.del(`/rag/documents/${id}`); load() }

  return (
    <div>
      <PageHeader title="Browser Extension" subtitle="A Chrome Manifest V3 extension that clips the page you are reading into this Studio. It extracts the main article text in the page, redacts personal data, then chunks, embeds and stores it in the vector DB, so RAG chat can cite it. It can also summarize long pages with map-reduce, or answer questions about a page without saving it."
        concepts={['Chrome extensions (MV3)', 'Content extraction', 'Service workers', 'Map-reduce summarization', 'Context windows', 'Ingestion pipeline', 'PII redaction']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Puzzle className="h-4 w-4" />Install in Chrome</h2>
          <ol className="list-decimal space-y-1.5 pl-5 text-sm text-slate-300">{STEPS.map((s) => <li key={s}>{s}</li>)}</ol>
          <a className="btn w-fit" href="/api/clipper/extension.zip" download><Download className="h-4 w-4" />Download extension (.zip)</a>
          <p className="text-xs text-slate-500">The extension talks to the backend at http://localhost:8000 by default. Point it at a deployed Studio from its Settings page. The source is in the repo's <code>extension/</code> folder.</p>
          {accessToken() && <p className="text-xs text-slate-500">Sign-in is on, so the extension needs your access token: <button className="btn-ghost text-xs" onClick={() => navigator.clipboard.writeText(accessToken() ?? '')}>Copy access token</button> and paste it into the extension's Settings. It expires after about an hour.</p>}
        </div>
        <div className="card space-y-3">
          <h2 className="font-medium">Try it without the extension</h2>
          <div className="grid grid-cols-2 gap-2">
            <div><label className="label">Page URL</label><input className="input" placeholder="https://example.com/article" value={form.url} onChange={(e) => setForm({ ...form, url: e.target.value })} /></div>
            <div><label className="label">Title</label><input className="input" value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} /></div>
          </div>
          <div><label className="label">Page text ({form.text.length.toLocaleString()} characters)</label>
            <textarea className="input h-32" placeholder="Paste an article here" value={form.text} onChange={(e) => setForm({ ...form, text: e.target.value })} /></div>
          <div className="flex flex-wrap items-center gap-2">
            <select className="input max-w-[10rem]" value={form.style} onChange={(e) => setForm({ ...form, style: e.target.value })}>
              <option value="tldr">TL;DR</option><option value="bullets">Key points</option><option value="eli5">Explain simply</option><option value="study">Study notes + quiz</option>
            </select>
            <ModelSelect models={models} value={form.model} onChange={(v) => setForm({ ...form, model: v })} />
          </div>
          <div className="flex flex-wrap gap-2">
            <button className="btn" disabled={!ready} onClick={save}>Save to knowledge base</button>
            <button className="btn-ghost" disabled={!ready} onClick={() => summarize(false)}>Summarize</button>
            <button className="btn-ghost" disabled={!ready} onClick={() => summarize(true)}>Summarize and save</button>
          </div>
          {busy && <Spinner label={`${busy}…`} />}
          {status && <p className="text-sm text-emerald-300">{status}</p>}
          <ErrorBox error={error} />
          {summary && (
            <div className="rounded-lg bg-slate-800/50 p-3 text-sm">
              <div className="mb-2 text-xs text-slate-400">{summary.strategy === 'map_reduce' ? `Map-reduce: summarized ${summary.chunks} chunks, then combined the summaries` : 'Single pass: the whole page fit in one prompt'}{summary.truncated ? ' · page truncated to 60k characters' : ''}{summary.saved ? ' · saved to knowledge base' : ''}</div>
              <p className="whitespace-pre-wrap">{summary.summary}</p>
              <UsageBadge usage={summary.usage} />
            </div>
          )}
        </div>
      </div>
      <div className="card mt-4">
        <h2 className="mb-3 font-medium">Clipped pages ({clips.length})</h2>
        {!clips.length ? <p className="text-sm text-slate-500">Nothing clipped yet.</p> : (
          <div className="divide-y divide-slate-800">
            {clips.map((c) => {
              const Icon = KIND[c.kind]
              return (
                <div key={c.doc_id} className="flex items-center gap-3 py-2 text-sm">
                  <Icon className="h-4 w-4 shrink-0 text-indigo-300" />
                  <div className="min-w-0 flex-1">
                    <div className="truncate">{c.title}</div>
                    <a href={c.url} target="_blank" rel="noreferrer" className="block truncate text-xs text-slate-500 hover:text-indigo-300">{c.url}</a>
                  </div>
                  <span className="chip">{c.kind}</span><span className="chip">{c.chunks} chunks</span><span className="chip">{c.category}</span>
                  <button className="text-slate-500 hover:text-red-400" aria-label={`Delete ${c.title}`} onClick={() => remove(c.doc_id)}><Trash2 className="h-4 w-4" /></button>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
