import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { BarChart3, FileCode, GitBranch, Search, Send, Trash2 } from 'lucide-react'
import { api, streamSSE, type Usage } from '../api'
import { ErrorBox, ModelSelect, PageHeader, Spinner, UsageBadge } from '../components/ui'
import { useSystem } from '../useSystem'

type Repo = { id: string; name: string; url: string; ref: string | null; files: number; chunks: number; lines: number; languages: Record<string, number> }
type CodeHit = { id: number; path: string; start: number; end: number; symbol: string; kind: string; language: string; text: string; score: number; ranks?: Record<string, number> }
type Citation = { citation: string; path: string; start: number; end: number; retrieved: boolean; exists: boolean }
type FileView = { path: string; text: string; chunks: { start: number; end: number; symbol: string; kind: string }[]; focus?: [number, number] }
type Sym = { definitions: CodeHit[]; references: { path: string; line: number; text: string }[]; truncated: boolean }
type BenchRow = { chunking: string; retriever: string; chunks: number; hit1: number; hit3: number; mrr: number; misses: string[] }
type Bench = { questions: number; files: number; embedding: string; rows: BenchRow[] }

const pct = (v: number) => `${Math.round(v * 100)}%`
const RETRIEVERS: Record<string, string> = {
  bm25_plain: 'BM25, plain words', bm25: 'BM25, code tokens', vector: 'Vector', hybrid: 'Hybrid (RRF)',
}

export default function CodeRAG() {
  const { system } = useSystem()
  const [tab, setTab] = useState<'ask' | 'symbols' | 'bench'>('ask')
  const [repos, setRepos] = useState<Repo[]>([])
  const [repo, setRepo] = useState('')
  const [url, setUrl] = useState('')
  const [indexing, setIndexing] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [file, setFile] = useState<FileView | null>(null)

  const refresh = async (select?: string) => {
    const r = await api.get<{ repos: Repo[] }>('/coderag/repos')
    setRepos(r.repos)
    setRepo((cur) => select ?? (r.repos.some((x) => x.id === cur) ? cur : r.repos[0]?.id ?? ''))
  }
  useEffect(() => { refresh().catch((e) => setError(String(e))) }, [])

  const index = async (target: string) => {
    setError(null); setIndexing('Starting…')
    try {
      let done: Repo | null = null
      await streamSSE('/coderag/index', { url: target }, (ev, data) => {
        const d = data as Record<string, unknown>
        if (ev === 'status') setIndexing(d.stage === 'download' ? 'Downloading from GitHub…' : `Embedding ${d.files} files…`)
        if (ev === 'progress') setIndexing(`Embedding chunks ${d.done}/${d.total}…`)
        if (ev === 'error') throw new Error(String(d.detail))
        if (ev === 'done') done = d as unknown as Repo
      })
      if (done) await refresh((done as Repo).id)
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setIndexing(null) }
  }

  const openFile = async (path: string, focus?: [number, number]) => {
    try {
      const f = await api.get<FileView>(`/coderag/file?repo=${encodeURIComponent(repo)}&path=${encodeURIComponent(path)}`)
      setFile({ ...f, focus })
    } catch (e) { setError(String(e)) }
  }

  const current = repos.find((r) => r.id === repo)
  return (
    <div className="space-y-6">
      <PageHeader title="Code RAG" subtitle="Index a GitHub repository and ask questions about its code. Answers cite file and line ranges, and every citation is checked."
        concepts={['AST chunking', 'Code-aware BM25', 'Hybrid retrieval', 'Citation checking', 'Retriever benchmark']} />
      <div className="card space-y-3">
        <div className="flex flex-wrap gap-2">
          <input className="input flex-1 min-w-[280px]" placeholder="https://github.com/owner/repo  (or …/tree/branch)" value={url} onChange={(e) => setUrl(e.target.value)} />
          <button className="btn-primary" disabled={!!indexing || !url.trim()} onClick={() => index(url)}><GitBranch size={16} /> Index repository</button>
          <button className="btn-secondary" disabled={!!indexing} onClick={() => index('studio')}>Index this Studio's backend</button>
        </div>
        <p className="text-xs text-slate-500">Public repositories up to 3,000 source files. Set GITHUB_TOKEN on the server for private repositories or higher rate limits.</p>
        {indexing && <Spinner label={indexing} />}
        {repos.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {repos.map((r) => (
              <div key={r.id} className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-sm ${r.id === repo ? 'border-indigo-500 bg-indigo-50' : 'border-slate-200'}`}>
                <button onClick={() => { setRepo(r.id); setFile(null) }}>{r.name}{r.ref ? `@${r.ref}` : ''} <span className="text-slate-500">· {r.files} files · {r.chunks} chunks</span></button>
                <button title="Delete index" onClick={async () => { await api.del(`/coderag/repos/${r.id}`); await refresh() }}><Trash2 size={14} className="text-slate-400 hover:text-red-500" /></button>
              </div>
            ))}
          </div>
        )}
        {current && <p className="text-xs text-slate-500">{current.lines.toLocaleString()} lines · {Object.entries(current.languages).sort((a, b) => b[1] - a[1]).map(([l, n]) => `${l} ${n}`).join(' · ')}</p>}
      </div>
      <ErrorBox error={error} />
      <div className="flex gap-2">
        {(['ask', 'symbols', 'bench'] as const).map((t) => (
          <button key={t} className={tab === t ? 'btn-primary' : 'btn-secondary'} onClick={() => setTab(t)}>
            {t === 'ask' ? 'Ask' : t === 'symbols' ? 'Find symbol' : 'Retriever benchmark'}
          </button>
        ))}
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          {tab === 'ask' && <Ask repo={repo} models={system} onOpen={openFile} setError={setError} />}
          {tab === 'symbols' && <Symbols repo={repo} onOpen={openFile} setError={setError} />}
          {tab === 'bench' && <Benchmark setError={setError} />}
        </div>
        <div>{file ? <Viewer file={file} /> : <div className="card text-sm text-slate-500"><FileCode size={16} className="inline" /> Click a citation or a snippet to open the file here.</div>}</div>
      </div>
    </div>
  )
}

function Ask({ repo, models, onOpen, setError }: { repo: string; models: ReturnType<typeof useSystem>['system']; onOpen: (p: string, f?: [number, number]) => void; setError: (e: string | null) => void }) {
  const [q, setQ] = useState('')
  const [model, setModel] = useState('')
  const [mode, setMode] = useState('hybrid')
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState('')
  const [hits, setHits] = useState<CodeHit[]>([])
  const [cites, setCites] = useState<Citation[] | null>(null)
  const [usage, setUsage] = useState<Usage | null>(null)
  useEffect(() => { if (models && !model) setModel(models.default_model) }, [models, model])
  useEffect(() => { setAnswer(''); setHits([]); setCites(null); setUsage(null) }, [repo])

  const run = async () => {
    setBusy(true); setError(null); setAnswer(''); setHits([]); setCites(null); setUsage(null)
    try {
      await streamSSE('/coderag/ask', { repo, query: q, model, mode, k: 6 }, (ev, data) => {
        if (ev === 'sources') setHits(data as CodeHit[])
        if (ev === 'token') setAnswer((a) => a + (data as string))
        if (ev === 'citations') setCites(data as Citation[])
        if (ev === 'error') setError((data as { detail: string }).detail)
        if (ev === 'done') setUsage(data as Usage)
      })
    } catch (e) { setError(e instanceof Error ? e.message : String(e)) } finally { setBusy(false) }
  }
  const valid = cites?.filter((c) => c.retrieved).length ?? 0
  return (
    <>
      <div className="card space-y-3">
        <textarea className="input h-20" placeholder="Where is the daily limit on model calls enforced?" value={q} onChange={(e) => setQ(e.target.value)} />
        <div className="flex flex-wrap items-center gap-2">
          {models && <ModelSelect models={models.models} value={model} onChange={setModel} />}
          <select className="input w-auto" value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="hybrid">Hybrid</option><option value="bm25">BM25</option><option value="vector">Vector</option>
          </select>
          <button className="btn-primary" disabled={busy || !repo || !q.trim()} onClick={run}><Send size={16} /> Ask</button>
        </div>
        {!repo && <p className="text-xs text-slate-500">Index a repository first.</p>}
      </div>
      {(answer || busy) && (
        <div className="card space-y-2">
          {busy && !answer && <Spinner label="Retrieving and generating…" />}
          <div className="prose prose-sm max-w-none"><ReactMarkdown>{answer}</ReactMarkdown></div>
          {cites && (
            <div className="space-y-1 border-t pt-2 text-xs">
              <div className="font-medium">{cites.length ? `Citations: ${valid}/${cites.length} point at retrieved snippets` : 'The answer has no [path:lines] citations.'}</div>
              {cites.map((c, i) => (
                <button key={i} className={`mr-2 rounded px-1.5 py-0.5 ${c.retrieved ? 'bg-green-100 text-green-800' : c.exists ? 'bg-amber-100 text-amber-800' : 'bg-red-100 text-red-800'}`}
                  title={c.retrieved ? 'Matches a retrieved snippet' : c.exists ? 'Real lines, but not from the retrieved snippets' : 'File or lines do not exist'}
                  onClick={() => c.exists && onOpen(c.path, [c.start, c.end])}>{c.citation}</button>
              ))}
            </div>
          )}
          <UsageBadge usage={usage} />
        </div>
      )}
      {hits.length > 0 && <Snippets hits={hits} onOpen={onOpen} />}
    </>
  )
}

function Snippets({ hits, onOpen }: { hits: CodeHit[]; onOpen: (p: string, f?: [number, number]) => void }) {
  return (
    <div className="card space-y-2">
      <div className="text-sm font-medium">Retrieved snippets</div>
      {hits.map((h) => (
        <button key={h.id} className="block w-full rounded border border-slate-200 p-2 text-left hover:border-indigo-400" onClick={() => onOpen(h.path, [h.start, h.end])}>
          <div className="flex justify-between text-xs"><span className="font-mono">{h.path}:{h.start}-{h.end}</span>
            <span className="text-slate-500">{h.symbol || h.kind}{h.ranks ? ` · ${Object.entries(h.ranks).map(([k, v]) => `${k} #${v}`).join(', ')}` : ''}</span></div>
          <pre className="mt-1 max-h-24 overflow-hidden text-[11px] text-slate-600">{h.text.split('\n').slice(0, 6).join('\n')}</pre>
        </button>
      ))}
    </div>
  )
}

function Viewer({ file }: { file: FileView }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { ref.current?.querySelector('[data-focus="1"]')?.scrollIntoView({ block: 'center' }) }, [file])
  const starts = new Map(file.chunks.map((c) => [c.start, c]))
  return (
    <div className="card">
      <div className="mb-2 font-mono text-sm">{file.path}</div>
      <div ref={ref} className="max-h-[70vh] overflow-auto rounded bg-slate-950 p-2 font-mono text-[12px] text-slate-200">
        {file.text.split('\n').map((line, i) => {
          const n = i + 1
          const on = file.focus && n >= file.focus[0] && n <= file.focus[1]
          const c = starts.get(n)
          return (
            <div key={i} data-focus={file.focus && n === file.focus[0] ? '1' : undefined} className={on ? 'bg-indigo-900/70' : ''}>
              {c && <div className="mt-1 border-t border-slate-700 text-[10px] text-sky-400">chunk: {c.symbol || c.kind} ({c.start}-{c.end})</div>}
              <span className="inline-block w-10 select-none pr-2 text-right text-slate-500">{n}</span><span className="whitespace-pre">{line}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function Symbols({ repo, onOpen, setError }: { repo: string; onOpen: (p: string, f?: [number, number]) => void; setError: (e: string | null) => void }) {
  const [name, setName] = useState('')
  const [res, setRes] = useState<Sym | null>(null)
  useEffect(() => setRes(null), [repo])
  const run = async () => {
    setError(null)
    try { setRes(await api.get<Sym>(`/coderag/symbols?repo=${encodeURIComponent(repo)}&name=${encodeURIComponent(name)}`)) } catch (e) { setError(String(e)) }
  }
  return (
    <>
      <div className="card flex gap-2">
        <input className="input flex-1" placeholder="Function or class name, e.g. quota_slot or ChromaStore.search" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} />
        <button className="btn-primary" disabled={!repo || !name.trim()} onClick={run}><Search size={16} /> Find</button>
      </div>
      {res && (
        <div className="card space-y-3 text-sm">
          <div className="font-medium">Definitions ({res.definitions.length})</div>
          {res.definitions.map((d) => <button key={d.id} className="block font-mono text-xs text-indigo-700" onClick={() => onOpen(d.path, [d.start, d.end])}>{d.path}:{d.start}-{d.end} · {d.symbol}</button>)}
          <div className="font-medium">References ({res.references.length}{res.truncated ? '+' : ''})</div>
          {res.references.map((r, i) => (
            <button key={i} className="block w-full truncate text-left font-mono text-xs" onClick={() => onOpen(r.path, [r.line, r.line])}>
              <span className="text-indigo-700">{r.path}:{r.line}</span> <span className="text-slate-600">{r.text}</span>
            </button>
          ))}
        </div>
      )}
    </>
  )
}

function Benchmark({ setError }: { setError: (e: string | null) => void }) {
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<Bench | null>(null)
  const run = async () => {
    setBusy(true); setError(null)
    try { setRes(await api.post<Bench>('/coderag/benchmark')) } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  return (
    <div className="card space-y-3 text-sm">
      <p>20 questions about this Studio's backend, each with the file that answers it. Compares chunking by functions and classes against fixed 60-line windows, and four retrievers. A hit means the right file is among the top retrieved files.</p>
      <button className="btn-primary" disabled={busy} onClick={run}><BarChart3 size={16} /> Run benchmark (about 15 s)</button>
      {busy && <Spinner label="Indexing twice and running 160 searches…" />}
      {res && (
        <>
          <table className="w-full text-xs">
            <thead><tr className="text-left text-slate-500"><th>Chunking</th><th>Retriever</th><th>Hit@1</th><th>Hit@3</th><th>MRR</th></tr></thead>
            <tbody>{res.rows.map((r, i) => (
              <tr key={i} className="border-t" title={r.misses.length ? `Missed in top 3:\n${r.misses.join('\n')}` : 'No misses in top 3'}>
                <td>{r.chunking} ({r.chunks})</td><td>{RETRIEVERS[r.retriever] ?? r.retriever}</td><td>{pct(r.hit1)}</td><td>{pct(r.hit3)}</td><td>{r.mrr.toFixed(2)}</td>
              </tr>))}</tbody>
          </table>
          <p className="text-xs text-slate-500">{res.files} files · embeddings: {res.embedding}. Hover a row to see the questions it missed.</p>
        </>
      )}
    </div>
  )
}
