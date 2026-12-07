import { useEffect, useRef, useState } from 'react'
import { Mic, Square, Upload, Volume2 } from 'lucide-react'
import { api, type Hit, type Usage } from '../api'
import { ErrorBox, PageHeader, Spinner, UsageBadge } from '../components/ui'

type AudioStats = { duration_s: number; rms_db: number; peak: number; silence_ratio: number; zero_crossing_rate: number; waveform: number[] }
type Transcript = { text: string; model: string; latency_ms: number; language: string | null; audio: AudioStats; segments: { start: number; end: number; text: string }[] }
type VoiceResp = { transcript: Transcript; answer: string; sources: Hit[]; llm_usage: Usage; audio?: { mime: string; b64: string; model: string; latency_ms: number }; audio_error?: string }

function Waveform({ data }: { data: number[] }) {
  return (
    <div className="flex h-16 items-center gap-[2px]">
      {data.map((v, i) => <div key={i} className="w-[3px] rounded bg-indigo-400" style={{ height: `${Math.max(v * 100, 3)}%` }} />)}
    </div>
  )
}

export default function VoiceAssistant() {
  const [recording, setRecording] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<VoiceResp | null>(null)
  const [ttsText, setTtsText] = useState('Hello! I am your AI engineering assistant. I can listen, think and speak.')
  const [ttsUrl, setTtsUrl] = useState<string | null>(null)
  const [ttsMeta, setTtsMeta] = useState<string>('')
  const recRef = useRef<MediaRecorder | null>(null)
  const chunks = useRef<Blob[]>([])
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => () => {
    const rec = recRef.current
    if (rec && rec.state !== 'inactive') {
      rec.onstop = null
      rec.stop()
      rec.stream.getTracks().forEach((t) => t.stop())
    }
  }, [])

  const send = async (blob: Blob, name: string) => {
    setBusy('Transcribing → retrieving → generating → speaking…'); setError(null); setResult(null)
    try {
      const fd = new FormData(); fd.append('file', blob, name)
      const r = await api.form<VoiceResp>('/audio/voice-chat', fd)
      setResult(r)
      if (r.audio_error) setError(`Answer shown without audio: ${r.audio_error}`)
      if (r.audio) new Audio(`data:${r.audio.mime};base64,${r.audio.b64}`).play().catch(() => {})
    } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }

  const start = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(stream)
      chunks.current = []
      rec.ondataavailable = (e) => chunks.current.push(e.data)
      rec.onstop = () => { stream.getTracks().forEach((t) => t.stop()); send(new Blob(chunks.current, { type: rec.mimeType }), 'recording.webm') }
      rec.start(); recRef.current = rec; setRecording(true)
    } catch { setError('Microphone access denied or unavailable. You can upload an audio file instead.') }
  }
  const stop = () => { recRef.current?.stop(); setRecording(false) }

  const speak = async () => {
    setBusy('Synthesizing speech…'); setError(null)
    try {
      const res = await fetch('/api/audio/speak', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: ttsText }) })
      if (!res.ok) throw new Error(await res.text())
      setTtsMeta(`${res.headers.get('X-TTS-Model')} · ${(Number(res.headers.get('X-TTS-Latency-Ms')) / 1000).toFixed(2)}s`)
      const url = URL.createObjectURL(await res.blob()); setTtsUrl(url); new Audio(url).play().catch(() => {})
    } catch (e) { setError((e as Error).message) } finally { setBusy(null) }
  }

  return (
    <div>
      <PageHeader title="Voice Assistant" subtitle="A voice agent pipeline like Vapi: speech-to-text with Whisper, then audio analysis, RAG over your knowledge base, an LLM answer, and text-to-speech back to you. Every stage is timed."
        concepts={['Speech-to-text (Whisper)', 'Text-to-speech (VITS / OpenAI TTS)', 'Audio processing', 'Voice agents', 'RAG', 'Multimodal']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <div className="card space-y-4">
          <h2 className="font-medium">Talk to your knowledge base</h2>
          <div className="flex flex-wrap items-center gap-3">
            {!recording ? (
              <button className="btn" disabled={!!busy} onClick={start}><Mic className="h-4 w-4" />Start recording</button>
            ) : (
              <button className="btn bg-red-600 hover:bg-red-500" onClick={stop}><Square className="h-4 w-4" />Stop & send</button>
            )}
            <input ref={fileRef} type="file" accept="audio/*" className="hidden" onChange={(e) => e.target.files?.[0] && send(e.target.files[0], e.target.files[0].name)} />
            <button className="btn-ghost" disabled={!!busy} onClick={() => fileRef.current?.click()}><Upload className="h-4 w-4" />Upload audio</button>
            {recording && <span className="flex items-center gap-2 text-sm text-red-400"><span className="h-2 w-2 animate-pulse rounded-full bg-red-500" />Recording…</span>}
          </div>
          {busy && <Spinner label={busy} />}
          <ErrorBox error={error} />
          {result && (
            <div className="space-y-4 text-sm">
              <div>
                <div className="label">You said</div>
                <div className="rounded-lg bg-slate-800/60 p-3">{result.transcript.text || <em className="text-slate-500">(no speech detected)</em>}</div>
                <div className="mt-1 text-xs text-slate-500">{result.transcript.model} · {(result.transcript.latency_ms / 1000).toFixed(2)}s · lang {result.transcript.language ?? '—'}</div>
              </div>
              <div>
                <div className="label">Assistant</div>
                <div className="rounded-lg bg-indigo-600/15 p-3">{result.answer}</div>
                <UsageBadge usage={result.llm_usage} />
                {result.audio && (
                  <div className="mt-2">
                    <audio controls src={`data:${result.audio.mime};base64,${result.audio.b64}`} className="w-full" />
                    <div className="text-xs text-slate-500">TTS: {result.audio.model} · {(result.audio.latency_ms / 1000).toFixed(2)}s</div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="space-y-4">
          {result && (
            <div className="card">
              <h2 className="mb-3 font-medium">Audio analysis</h2>
              <Waveform data={result.transcript.audio.waveform} />
              <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
                {[
                  ['Duration', `${result.transcript.audio.duration_s}s`], ['Loudness', `${result.transcript.audio.rms_db} dB`],
                  ['Peak', result.transcript.audio.peak], ['Silence', `${(result.transcript.audio.silence_ratio * 100).toFixed(0)}%`],
                  ['Zero-crossing', result.transcript.audio.zero_crossing_rate], ['Segments', result.transcript.segments.length],
                ].map(([k, v]) => <div key={k as string} className="rounded-lg border border-slate-800 p-2"><div className="text-slate-500">{k}</div><div className="font-medium">{v}</div></div>)}
              </div>
            </div>
          )}
          <div className="card space-y-3">
            <h2 className="font-medium">Text-to-speech</h2>
            <textarea className="input h-24" value={ttsText} onChange={(e) => setTtsText(e.target.value)} />
            <button className="btn" disabled={!!busy || !ttsText.trim()} onClick={speak}><Volume2 className="h-4 w-4" />Speak</button>
            {ttsUrl && <><audio controls src={ttsUrl} className="w-full" /><div className="text-xs text-slate-500">{ttsMeta}</div></>}
          </div>
        </div>
      </div>
    </div>
  )
}
