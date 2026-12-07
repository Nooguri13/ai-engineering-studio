import { useEffect, useState } from 'react'
import { FileSearch, Play, Trash2, Upload, DatabaseZap, Gauge } from 'lucide-react'
import { api } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type Block = { type: string; text: string; bbox: number[]; size: number; confidence: number | null; rows?: string[][] }
type Page = { n: number; width: number; height: number; method: string; ocr_confidence: number | null; ms: number; blocks: Block[] }
type Stats = { pages: number; ms: number; blocks: number; ocr_pages: number; tables: number; headings: number }
type Doc = {
  id: string; name: string; kind: string; pages: Page[]; fields: Record<string, string>; markdown: string
  plain_text: string | null; stats: Stats; kb_doc_id: string | null
}
type DocSummary = { id: string; name: string; kind: string; created: number; stats: Stats; kb_doc_id: string | null }
type Sample = { name: string; bytes: number; has_text_layer: boolean; tables: number }
type BenchRow = { document: string; method: string; ms: number; reading_order: number | null; table_cells: number; characters: number }

const COLORS: Record<string, string> = {
  title: 'border-fuchsia-400 bg-fuchsia-400/10', heading: 'border-amber-400 bg-amber-400/10', paragraph: 'border-sky-400 bg-sky-400/5',
  list: 'border-teal-400 bg-teal-400/10', caption: 'border-violet-400 bg-violet-400/10', table: 'border-emerald-400 bg-emerald-400/10',
  header: 'border-slate-500 bg-slate-500/10', footer: 'border-slate-500 bg-slate-500/10',
}
const TABS = ['Markdown', 'Tables', 'Fields', 'Plain text vs layout'] as const
const pct = (v: number | null) => (v === null ? '—' : `${Math.round(v * 100)}%`)

function PagePreview({ doc, page }: { doc: Doc; page: Page }) {
  const [url, setUrl] = useState<string>()
  const [hover, setHover] = useState<Block | null>(null)
  useEffect(() => {
    let objectUrl: string | undefined
    let live = true
    fetch(`/api/docai/docs/${doc.id}/pages/${page.n}.png`).then((r) => (r.ok ? r.blob() : null)).then((b) => {
      if (b && live) { objectUrl = URL.createObjectURL(b); setUrl(objectUrl) }
    }).catch(() => {})
    return () => { live = false; if (objectUrl) URL.revokeObjectURL(objectUrl) }
  }, [doc.id, page.n])
  return (
    <div>
      <div className="relative overflow-hidden rounded-lg border border-slate-800 bg-white">
        {url ? <img src={url} alt={`Page ${page.n}`} className="w-full" /> : <div className="aspect-[3/4] w-full animate-pulse bg-slate-800" />}
        {page.blocks.map((b, i) => {
          const [x0, y0, x1, y1] = b.bbox
          return (
            <div key={i} onMouseEnter={() => setHover(b)} onMouseLeave={() => setHover(null)}
              className={`absolute border ${COLORS[b.type] ?? 'border-slate-400'}`}
              style={{ left: `${(x0 / page.width) * 100}%`, top: `${(y0 / page.height) * 100}%`, width: `${((x1 - x0) / page.width) * 100}%`, height: `${((y1 - y0) / page.height) * 100}%` }}>
              <span className="absolute -left-px -top-4 bg-slate-950/80 px-1 text-[10px] leading-4 text-slate-200">{i + 1}</span>
            </div>
          )
        })}
      </div>
      <div className="mt-2 min-h-10 text-xs text-slate-400">
        {hover ? <><span className="chip mr-2">{hover.type}</span>{hover.text.slice(0, 160)}{hover.confidence !== null && <span className="ml-2 text-slate-500">OCR {pct(hover.confidence)}</span>}</>
          : 'Numbers show the reading order. Hover a box to see its text.'}
      </div>
    </div>
  )
}

export default function DocumentAI() {
  const [samples, setSamples] = useState<Sample[]>([])
  const [docs, setDocs] = useState<DocSummary[]>([])
  const [doc, setDoc] = useState<Doc | null>(null)
  const [pageN, setPageN] = useState(1)
  const [tab, setTab] = useState<(typeof TABS)[number]>('Markdown')
  const [ocr, setOcr] = useState('auto')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [kbMsg, setKbMsg] = useState<string | null>(null)
  const [bench, setBench] = useState<BenchRow[] | null>(null)

  const loadDocs = () => api.get<{ docs: DocSummary[] }>('/docai/docs').then((r) => setDocs(r.docs)).catch(() => {})
  useEffect(() => {
    api.get<{ samples: Sample[] }>('/docai/samples').then((r) => setSamples(r.samples)).catch((e) => setError(String(e.message ?? e)))
    loadDocs()
  }, [])

  const run = async (label: string, p: Promise<Doc>) => {
    setBusy(label); setError(null); setKbMsg(null)
    try { const d = await p; setDoc(d); setPageN(1); setTab(Object.keys(d.fields).length ? 'Fields' : 'Markdown'); loadDocs() }
    catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const analyzeSample = (name: string) => run(`Analysing ${name}…`, api.post<Doc>(`/docai/samples/${name}?ocr=${ocr}`))
  const upload = (f: File) => {
    const form = new FormData(); form.append('file', f); form.append('ocr', ocr)
    run(`Analysing ${f.name}…`, api.form<Doc>('/docai/analyze', form))
  }
  const open = (id: string) => run('Loading…', api.get<Doc>(`/docai/docs/${id}`))
  const remove = (id: string) => api.del(`/docai/docs/${id}`).then(() => { if (doc?.id === id) setDoc(null); loadDocs() }).catch((e) => setError(e.message))
  const toKb = async () => {
    if (!doc) return
    setBusy('Embedding into the knowledge base…'); setError(null)
    try {
      const r = await api.post<{ doc_id: string; chunks: number; tables: number }>(`/docai/docs/${doc.id}/kb`)
      setKbMsg(`Added ${r.chunks} chunks (${r.tables} table chunks) to the knowledge base. Ask about it on the RAG Knowledge Base page.`)
      setDoc({ ...doc, kb_doc_id: r.doc_id }); loadDocs()
    } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const runBench = async () => {
    setBusy('Benchmarking parsers on the samples…'); setError(null)
    try { setBench((await api.post<{ results: BenchRow[] }>('/docai/benchmark')).results) } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const page = doc?.pages.find((p) => p.n === pageN)
  const tables = doc?.pages.flatMap((p) => p.blocks.filter((b) => b.type === 'table').map((b) => ({ page: p.n, rows: b.rows ?? [] }))) ?? []

  return (
    <div className="space-y-6">
      <PageHeader title="Document AI" subtitle="Turn PDFs and scans into structured text: layout analysis, reading order, OCR, tables and key fields, then feed the knowledge base."
        concepts={['Layout analysis', 'Reading order', 'OCR (RapidOCR / ONNX)', 'Table extraction', 'Key-value extraction', 'Section-aware chunking']} />
      <ErrorBox error={error} />

      <section className="card space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          {samples.map((s) => (
            <button key={s.name} className="btn-ghost" disabled={!!busy} onClick={() => analyzeSample(s.name)}
              title={s.has_text_layer ? 'Digital PDF with a text layer' : 'Scanned PDF: an image with no text layer, so it needs OCR'}>
              <FileSearch className="h-4 w-4" />{s.name}{!s.has_text_layer && <span className="chip">scan</span>}
            </button>
          ))}
          <label className="btn cursor-pointer">
            <Upload className="h-4 w-4" />Upload PDF or image
            <input type="file" className="hidden" accept=".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff" disabled={!!busy}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = '' }} />
          </label>
          <label className="text-sm" title="Auto runs OCR only on pages with no text layer. Always forces OCR, e.g. when the text layer is garbled.">
            OCR <select className="input ml-1 w-auto" value={ocr} onChange={(e) => setOcr(e.target.value)}>
              <option value="auto">auto</option><option value="always">always</option><option value="never">never</option>
            </select>
          </label>
        </div>
        <p className="text-xs text-slate-500">PDFs up to 20 pages and 20 MB. OCR runs on the CPU at about 1–2 s per page.</p>
        {busy && <Spinner label={busy} />}
        {docs.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {docs.map((d) => (
              <span key={d.id} className={`chip gap-2 ${doc?.id === d.id ? 'ring-1 ring-indigo-500' : ''}`}>
                <button onClick={() => open(d.id)}>{d.name} · {d.stats.pages}p{d.kb_doc_id ? ' · in KB' : ''}</button>
                <button aria-label={`Delete ${d.name}`} onClick={() => remove(d.id)}><Trash2 className="h-3 w-3 hover:text-red-400" /></button>
              </span>
            ))}
          </div>
        )}
      </section>

      {doc && page && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
            <Stat label="Pages" value={doc.stats.pages} />
            <Stat label="Method" value={page.method === 'ocr' ? 'OCR' : 'Text layer'} />
            <Stat label="OCR confidence" value={pct(page.ocr_confidence)} />
            <Stat label="Time" value={`${(doc.stats.ms / 1000).toFixed(1)} s`} />
            <Stat label="Headings" value={doc.stats.headings} />
            <Stat label="Tables" value={doc.stats.tables} />
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            <section className="card space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="font-semibold">Layout</h3>
                {doc.pages.map((p) => <button key={p.n} className={`chip ${p.n === pageN ? 'bg-indigo-600 text-white' : ''}`} onClick={() => setPageN(p.n)}>p{p.n}</button>)}
                <span className="ml-auto flex flex-wrap gap-1">{Object.keys(COLORS).filter((k) => k !== 'footer').map((k) => <span key={k} className={`rounded border px-1 text-[10px] ${COLORS[k]}`}>{k === 'header' ? 'header/footer' : k}</span>)}</span>
              </div>
              <PagePreview doc={doc} page={page} />
            </section>
            <section className="card space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                {TABS.map((t) => <button key={t} className={`chip ${t === tab ? 'bg-indigo-600 text-white' : ''}`} onClick={() => setTab(t)}>{t}</button>)}
                <button className="btn-ghost ml-auto" disabled={!!busy || !!doc.kb_doc_id} onClick={toKb}
                  title="Section-aware chunks: text is split under its heading and every table becomes one chunk with its caption">
                  <DatabaseZap className="h-4 w-4" />{doc.kb_doc_id ? 'In knowledge base' : 'Add to knowledge base'}
                </button>
              </div>
              {kbMsg && <p className="text-sm text-emerald-300">{kbMsg}</p>}
              {tab === 'Markdown' && <pre className="max-h-[640px] overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-xs text-slate-300">{doc.markdown}</pre>}
              {tab === 'Tables' && (tables.length ? tables.map((t, i) => (
                <div key={i} className="overflow-auto">
                  <div className="mb-1 text-xs text-slate-500">Table {i + 1} · page {t.page}</div>
                  <table className="w-full text-xs">
                    <tbody>{t.rows.map((r, j) => <tr key={j} className={j === 0 ? 'font-semibold text-slate-200' : 'text-slate-400'}>{r.map((c, k) => <td key={k} className="border border-slate-800 px-2 py-1">{c}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              )) : <p className="text-sm text-slate-500">No ruled tables found.</p>)}
              {tab === 'Fields' && (Object.keys(doc.fields).length ? (
                <table className="w-full text-sm"><tbody>{Object.entries(doc.fields).map(([k, v]) => (
                  <tr key={k} className="border-b border-slate-800"><td className="py-1 pr-4 text-slate-400">{k}</td><td className="font-mono text-slate-200">{v}</td></tr>
                ))}</tbody></table>
              ) : <p className="text-sm text-slate-500">No "Label: value" fields found.</p>)}
              {tab === 'Plain text vs layout' && (
                <div className="grid gap-3 md:grid-cols-2">
                  <div><div className="label">Plain pypdf text (the default PDF parser)</div>
                    <pre className="max-h-[600px] overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-xs text-slate-400">{doc.plain_text === null ? 'Images have no text layer.' : doc.plain_text.trim() || '(empty: this page is an image, so only OCR can read it)'}</pre></div>
                  <div><div className="label">Layout-aware Markdown</div>
                    <pre className="max-h-[600px] overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 text-xs text-slate-300">{doc.markdown}</pre></div>
                </div>
              )}
            </section>
          </div>
        </>
      )}

      <section className="card space-y-3">
        <div className="flex items-center gap-3">
          <h3 className="font-semibold">Parser benchmark</h3>
          <button className="btn-ghost" disabled={!!busy} onClick={runBench}><Gauge className="h-4 w-4" />Run on the samples</button>
        </div>
        <p className="text-xs text-slate-500">Reading order: share of the true words recovered in the right order (longest common subsequence). Table cells: share of true cells found at the right row and column.</p>
        {bench && (
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-500"><tr><th>Document</th><th>Parser</th><th>Reading order</th><th>Table cells</th><th>Time</th></tr></thead>
            <tbody>{bench.map((r, i) => (
              <tr key={i} className="border-t border-slate-800">
                <td className="py-1">{r.document}</td><td>{r.method}</td><td>{pct(r.reading_order)}</td><td>{pct(r.table_cells)}</td><td>{r.ms} ms</td>
              </tr>
            ))}</tbody>
          </table>
        )}
        {!bench && <p className="text-sm text-slate-500"><Play className="mr-1 inline h-3 w-3" />Compares plain text extraction with layout analysis and OCR on the three samples (about 3 s).</p>}
      </section>
    </div>
  )
}
