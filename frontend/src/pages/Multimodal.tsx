import { useCallback, useEffect, useMemo, useState } from 'react'
import { ImagePlus, Images, Search, Sparkles, Tags, Trash2, Wand2 } from 'lucide-react'
import { api, fmtUSD } from '../api'
import { ErrorBox, PageHeader, ScoreBar, Spinner } from '../components/ui'

type Img = { id: string; source: string; caption: string; prompt?: string; score?: number }
type Status = { images: number; openai: boolean; models: Record<string, string> }
type Caption = { caption: string; model: string; latency_ms: number; cost_usd: number }
type Score = { label: string; score: number; similarity: number }
type Gen = { b64: string; model: string; latency_ms: number; cost_usd: number; seed: number | null; nsfw_filtered: boolean; saved: Img | null }

const src = (id: string) => `/api/vision/images/${id}/file`
const fileForm = (file: File, extra: Record<string, string> = {}) => {
  const f = new FormData()
  f.append('file', file)
  Object.entries(extra).forEach(([k, v]) => f.append(k, v))
  return f
}

/** Loads the image with fetch, so the sign-in token is sent (a plain <img src> can't carry it). */
function AuthImg({ id, alt }: { id: string; alt: string }) {
  const [url, setUrl] = useState<string>()
  useEffect(() => {
    let objectUrl: string | undefined
    let live = true
    fetch(src(id)).then((r) => (r.ok ? r.blob() : null)).then((b) => {
      if (b && live) { objectUrl = URL.createObjectURL(b); setUrl(objectUrl) }
    }).catch(() => {})
    return () => { live = false; if (objectUrl) URL.revokeObjectURL(objectUrl) }
  }, [id])
  return url ? <img src={url} alt={alt} className="aspect-square w-full object-cover" /> : <div className="aspect-square w-full animate-pulse bg-slate-800" />
}

function Thumb({ img, onDelete }: { img: Img; onDelete?: () => void }) {
  return (
    <div className="group relative overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
      <AuthImg id={img.id} alt={img.caption} />
      <div className="p-2 text-xs">
        <div className="text-slate-300">{img.caption}</div>
        <div className="mt-1 flex items-center justify-between text-slate-500">
          <span className="truncate">{img.source}</span>
          {img.score !== undefined && <span className="chip text-indigo-300">{img.score.toFixed(3)}</span>}
        </div>
      </div>
      {onDelete && <button aria-label="Delete image" onClick={onDelete} className="absolute right-1.5 top-1.5 hidden rounded bg-slate-950/80 p-1 text-slate-300 hover:text-red-400 group-hover:block"><Trash2 className="h-3.5 w-3.5" /></button>}
    </div>
  )
}

export default function Multimodal() {
  const [status, setStatus] = useState<Status | null>(null)
  const [gallery, setGallery] = useState<Img[]>([])
  const [query, setQuery] = useState('a dog playing outside')
  const [results, setResults] = useState<Img[] | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [provider, setProvider] = useState('local')
  const [cap, setCap] = useState<Caption | null>(null)
  const [labels, setLabels] = useState('car, dog, cat, food, landscape, city, boat')
  const [scores, setScores] = useState<Score[] | null>(null)
  const [gen, setGen] = useState({ prompt: 'a lighthouse on a cliff at sunset', negative_prompt: 'blurry, low quality', steps: 20, size: 384, seed: '', provider: 'local', save: true })
  const [genOut, setGenOut] = useState<Gen | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    const [s, g] = await Promise.all([api.get<Status>('/vision/status'), api.get<{ images: Img[] }>('/vision/images')])
    setStatus(s); setGallery(g.images)
  }, [])
  useEffect(() => { refresh().catch((e) => setError(e.message)) }, [refresh])

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }
  const pick = (f: File | null) => { setFile(f); setCap(null); setScores(null) }
  const preview = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  return (
    <div>
      <PageHeader title="Multimodal AI" subtitle="Models that connect images and text. CLIP embeds images and text into one vector space, so you can search photos by description, find similar images, or classify an image against any labels without training. BLIP writes captions, and a distilled Stable Diffusion model generates images from text on CPU."
        concepts={['CLIP', 'Multimodal embeddings', 'Image search', 'Zero-shot image classification', 'Image captioning', 'Diffusion models', 'Text-to-image', 'Vector database']} />
      <ErrorBox error={error} />
      {busy && <Spinner label={busy} />}

      <div className="card mt-2 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 font-medium"><Images className="h-4 w-4" />Image search with CLIP</h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {status && <span className="chip">{status.images} images · {status.models.embedding}</span>}
            <button className="btn-ghost" disabled={!!busy} onClick={() => run('Captioning and embedding sample images…', async () => { await api.post('/vision/samples'); await refresh() })}>Load sample images</button>
            <label className="btn-ghost cursor-pointer focus-within:ring-2 focus-within:ring-indigo-500"><ImagePlus className="h-4 w-4" />Add image
              <input type="file" accept="image/*" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) run('Captioning and indexing…', async () => { await api.form('/vision/images', fileForm(f, { provider: 'local' })); await refresh() }) }} />
            </label>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <input className="input max-w-md" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') (e.currentTarget.nextElementSibling as HTMLButtonElement | null)?.click() }} placeholder="Describe the image you want" />
          <button className="btn" disabled={!!busy || !query.trim()} onClick={() => run('Searching…', async () => setResults((await api.post<{ results: Img[] }>('/vision/search', { query, k: 8 })).results))}><Search className="h-4 w-4" />Search by text</button>
          <label className="btn-ghost cursor-pointer focus-within:ring-2 focus-within:ring-indigo-500">Search by image
            <input type="file" accept="image/*" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) run('Searching…', async () => setResults((await api.form<{ results: Img[] }>('/vision/search/image', fileForm(f, { k: '8' }))).results)) }} />
          </label>
          {results && <button className="btn-ghost" onClick={() => setResults(null)}>Show gallery</button>}
        </div>
        <div className="text-xs text-slate-400">{results ? `Top ${results.length} by cosine similarity between CLIP vectors` : gallery.length ? `Gallery (${gallery.length})` : 'Gallery is empty. Load the sample images or add your own.'}</div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-6">
          {(results ?? gallery).map((img) => <Thumb key={img.id} img={img} onDelete={results ? undefined : () => run('Deleting…', async () => { await api.del(`/vision/images/${img.id}`); await refresh() })} />)}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Tags className="h-4 w-4" />Caption and zero-shot classify</h2>
          <div className="flex flex-wrap items-center gap-2">
            <input type="file" accept="image/*" className="text-sm" onChange={(e) => pick(e.target.files?.[0] ?? null)} />
            <select className="input max-w-[12rem]" value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option value="local">Local · BLIP</option>
              <option value="openai" disabled={!status?.openai}>OpenAI vision{status?.openai ? '' : ' (no key)'}</option>
            </select>
          </div>
          {preview && <img src={preview} alt="Selected" className="max-h-56 rounded-lg border border-slate-800" />}
          <button className="btn" disabled={!!busy || !file} onClick={() => file && run('Captioning…', async () => setCap(await api.form<Caption>('/vision/caption', fileForm(file, { provider }))))}><Sparkles className="h-4 w-4" />Caption</button>
          {cap && <div className="rounded-lg border border-slate-800 p-3 text-sm"><div>“{cap.caption}”</div><div className="mt-2 flex flex-wrap gap-1.5 text-xs"><span className="chip">{cap.model}</span><span className="chip">{(cap.latency_ms / 1000).toFixed(2)}s</span><span className="chip text-emerald-300">{fmtUSD(cap.cost_usd)}</span></div></div>}
          <div><label className="label">Labels (comma separated)</label><input className="input" value={labels} onChange={(e) => setLabels(e.target.value)} /></div>
          <button className="btn-ghost" disabled={!!busy || !file} onClick={() => file && run('Classifying…', async () => setScores((await api.form<{ scores: Score[] }>('/vision/classify', fileForm(file, { labels }))).scores))}>Zero-shot classify</button>
          {scores && <div>{scores.map((s) => <ScoreBar key={s.label} label={`${s.label} (cos ${s.similarity.toFixed(3)})`} score={s.score} />)}</div>}
        </div>

        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><Wand2 className="h-4 w-4" />Text-to-image</h2>
          <div><label className="label">Prompt</label><textarea className="input h-16" value={gen.prompt} onChange={(e) => setGen({ ...gen, prompt: e.target.value })} /></div>
          <div><label className="label">Negative prompt</label><input className="input" value={gen.negative_prompt} onChange={(e) => setGen({ ...gen, negative_prompt: e.target.value })} /></div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div><label className="label">Model</label><select className="input" value={gen.provider} onChange={(e) => setGen({ ...gen, provider: e.target.value })}><option value="local">Local · BK-SDM-Tiny</option><option value="openai" disabled={!status?.openai}>gpt-image-1-mini{status?.openai ? '' : ' (no key)'}</option></select></div>
            <div><label className="label">Steps</label><input type="number" min={1} max={50} className="input" value={gen.steps} disabled={gen.provider !== 'local'} onChange={(e) => setGen({ ...gen, steps: Number(e.target.value) })} /></div>
            <div><label className="label">Size</label><select className="input" value={gen.size} disabled={gen.provider !== 'local'} onChange={(e) => setGen({ ...gen, size: Number(e.target.value) })}>{[256, 384, 512].map((s) => <option key={s} value={s}>{s}px</option>)}</select></div>
            <div><label className="label">Seed</label><input className="input" placeholder="random" value={gen.seed} disabled={gen.provider !== 'local'} onChange={(e) => setGen({ ...gen, seed: e.target.value.replace(/\D/g, '') })} /></div>
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={gen.save} onChange={(e) => setGen({ ...gen, save: e.target.checked })} />Add to the searchable gallery</label>
          <button className="btn" disabled={!!busy || !gen.prompt.trim()} onClick={() => run(gen.provider === 'local' ? 'Denoising on CPU (about 30–60 s)…' : 'Generating…', async () => {
            const out = await api.post<Gen>('/vision/generate', { ...gen, seed: gen.seed === '' ? null : Number(gen.seed), negative_prompt: gen.negative_prompt || null })
            setGenOut(out)
            if (out.saved) await refresh()
          })}><Wand2 className="h-4 w-4" />Generate</button>
          {genOut && (
            <div className="space-y-2">
              <img src={`data:image/png;base64,${genOut.b64}`} alt={gen.prompt} className="max-h-96 rounded-lg border border-slate-800" />
              {genOut.nsfw_filtered && <div className="text-xs text-amber-300">The safety checker flagged this image, so it was blanked and not saved.</div>}
              <div className="flex flex-wrap gap-1.5 text-xs"><span className="chip">{genOut.model}</span><span className="chip">{(genOut.latency_ms / 1000).toFixed(1)}s</span>{genOut.seed !== null && <span className="chip">seed {genOut.seed}</span>}<span className="chip text-emerald-300">{fmtUSD(genOut.cost_usd)}</span>{genOut.saved && <span className="chip text-indigo-300">saved to gallery</span>}</div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
