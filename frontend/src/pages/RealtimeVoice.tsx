import { useEffect, useRef, useState } from 'react'
import { FileAudio, Mic, MicOff, PhoneCall, PhoneOff, Send, Square } from 'lucide-react'
import { api, type ModelInfo } from '../api'
import { wsProtocols } from '../auth'
import { ErrorBox, ModelSelect, PageHeader } from '../components/ui'

type Metrics = { stt_ms?: number; first_token_ms?: number; first_audio_ms?: number; total_ms?: number }
type Turn = { id: number; user: string; assistant: string; interrupted?: boolean; metrics?: Metrics; sources?: { source: string; score: number }[] }
type Status = 'offline' | 'listening' | 'user' | 'thinking' | 'speaking'
type Ev = Record<string, unknown> & { type: string; turn?: number }

const SR = 16000
const CHUNK = 480
const WORKLET = `class Pcm extends AudioWorkletProcessor { process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true } }
registerProcessor('pcm', Pcm)`
const STATUS: Record<Status, [string, string]> = {
  offline: ['Offline', 'bg-slate-600'], listening: ['Listening', 'bg-emerald-500'], user: ['You are speaking', 'bg-sky-400 animate-pulse'],
  thinking: ['Thinking', 'bg-amber-400 animate-pulse'], speaking: ['Agent speaking', 'bg-indigo-400 animate-pulse'],
}

const toPcm16 = (f: Float32Array) => {
  const out = new Int16Array(f.length)
  for (let i = 0; i < f.length; i++) out[i] = Math.max(-1, Math.min(1, f[i])) * 32767
  return out.buffer
}
const fmt = (ms?: number) => (ms === undefined ? '—' : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`)

export default function RealtimeVoice() {
  const [status, setStatus] = useState<Status>('offline')
  const [turns, setTurns] = useState<Turn[]>([])
  const [partial, setPartial] = useState('')
  const [log, setLog] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [micOn, setMicOn] = useState(false)
  const [streaming, setStreaming] = useState(false)
  const [level, setLevel] = useState(0)
  const [text, setText] = useState('')
  const [models, setModels] = useState<ModelInfo[]>([])
  const [cfg, setCfg] = useState({ mode: 'rag', model: '', tts: 'auto', end_ms: 700 })
  const ws = useRef<WebSocket | null>(null)
  const out = useRef<AudioContext | null>(null)
  const playing = useRef(new Set<AudioBufferSourceNode>())
  const nextAt = useRef(0)
  const activeTurn = useRef(0)
  const turnDone = useRef(true)
  const mic = useRef<{ ctx: AudioContext; stream: MediaStream } | null>(null)
  const pending = useRef<number[]>([])
  const fileTimer = useRef<number | null>(null)

  useEffect(() => { api.get<{ models: ModelInfo[] }>('/llm/models').then((r) => setModels(r.models)).catch(() => {}) }, [])
  useEffect(() => () => hangUp(), []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ type: 'config', ...cfg, model: cfg.model || null }))
  }, [cfg])

  const stopPlayback = () => {
    playing.current.forEach((s) => { s.onended = null; s.stop() })
    playing.current.clear()
    nextAt.current = 0
  }
  const settle = () => { if (!playing.current.size && turnDone.current) setStatus((s) => (s === 'offline' || s === 'user' ? s : 'listening')) }
  // The server can only cancel a turn that is still generating; audio it already sent is stopped here.
  const bargeIn = () => {
    stopPlayback()
    const id = activeTurn.current
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, interrupted: true } : t)))
  }
  const updateTurn = (id: number, f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? f(t) : t)))

  const play = async (b64: string) => {
    const ctx = (out.current ??= new AudioContext())
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
    const buf = await ctx.decodeAudioData(bytes.buffer)
    const src = ctx.createBufferSource()
    src.buffer = buf
    src.connect(ctx.destination)
    const at = Math.max(ctx.currentTime + 0.02, nextAt.current)
    src.start(at)
    nextAt.current = at + buf.duration
    playing.current.add(src)
    setStatus('speaking')
    src.onended = () => { playing.current.delete(src); settle() }
  }

  const onEvent = (e: Ev) => {
    if (e.type !== 'token' && e.type !== 'audio') setLog((l) => [`${e.type} ${JSON.stringify({ ...e, type: undefined, b64: undefined, config: undefined })}`, ...l].slice(0, 40))
    switch (e.type) {
      case 'vad':
        if (e.state === 'speech') {
          if (playing.current.size) bargeIn()
          setStatus('user')
        } else setStatus((s) => (s === 'user' ? 'listening' : s))
        break
      case 'partial': setPartial(String(e.text)); break
      case 'transcript':
        setPartial('')
        if (!e.text) break
        activeTurn.current = e.turn!
        turnDone.current = false
        setTurns((ts) => [...ts.filter((t) => t.id !== e.turn), { id: e.turn!, user: String(e.text), assistant: '' }])
        setStatus('thinking')
        break
      case 'sources': updateTurn(e.turn!, (t) => ({ ...t, sources: e.sources as Turn['sources'] })); break
      case 'token': updateTurn(e.turn!, (t) => ({ ...t, assistant: t.assistant + String(e.text) })); break
      case 'audio': if (e.turn === activeTurn.current) play(String(e.b64)).catch(() => {}); break
      case 'interrupt':
        stopPlayback()
        turnDone.current = true
        if (e.merged) setTurns((ts) => ts.filter((t) => t.id !== e.turn))
        else updateTurn(e.turn!, (t) => ({ ...t, interrupted: true }))
        break
      case 'done':
        turnDone.current = true
        updateTurn(e.turn!, (t) => ({ ...t, metrics: e.metrics as Metrics }))
        settle()
        break
      case 'error': setError(String(e.message)); turnDone.current = true; settle(); break
    }
  }

  const connect = () => {
    setError(null)
    const sock = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/voice/ws`, wsProtocols())
    sock.binaryType = 'arraybuffer'
    sock.onopen = () => { sock.send(JSON.stringify({ type: 'config', ...cfg, model: cfg.model || null })); setStatus('listening') }
    sock.onmessage = (m) => onEvent(JSON.parse(m.data))
    sock.onclose = () => { setStatus('offline'); stopMic(); stopFile() }
    sock.onerror = () => setError('WebSocket connection failed. Is the backend running?')
    ws.current = sock
  }

  const sendAudio = (f: Float32Array) => {
    if (ws.current?.readyState !== WebSocket.OPEN) return
    pending.current.push(...f)
    while (pending.current.length >= CHUNK) ws.current.send(toPcm16(Float32Array.from(pending.current.splice(0, CHUNK))))
  }

  const startMic = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } })
      const ctx = new AudioContext({ sampleRate: SR })
      await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' })))
      const node = new AudioWorkletNode(ctx, 'pcm')
      const mute = ctx.createGain()
      mute.gain.value = 0
      ctx.createMediaStreamSource(stream).connect(node)
      node.connect(mute).connect(ctx.destination)
      let n = 0
      node.port.onmessage = (m: MessageEvent<Float32Array>) => {
        sendAudio(m.data)
        if (++n % 8 === 0) setLevel(Math.min(1, Math.sqrt(m.data.reduce((a, v) => a + v * v, 0) / m.data.length) * 8))
      }
      mic.current = { ctx, stream }
      setMicOn(true)
    } catch { setError('Microphone unavailable. Use "Stream an audio file" or type a message instead.') }
  }
  function stopMic() {
    mic.current?.stream.getTracks().forEach((t) => t.stop())
    mic.current?.ctx.close()
    mic.current = null
    setMicOn(false)
    setLevel(0)
  }

  const streamFile = async (file: File) => {
    const ctx = new AudioContext({ sampleRate: SR })
    const audio = (await ctx.decodeAudioData(await file.arrayBuffer())).getChannelData(0)
    ctx.close()
    const padded = new Float32Array(audio.length + Math.ceil((SR * (cfg.end_ms + 500)) / 1000))
    padded.set(audio)
    let i = 0
    setStreaming(true)
    fileTimer.current = window.setInterval(() => {
      if (i >= padded.length) return stopFile()
      const f = padded.subarray(i, i + CHUNK)
      sendAudio(f)
      setLevel(Math.min(1, Math.sqrt(f.reduce((a, v) => a + v * v, 0) / f.length) * 8))
      i += CHUNK
    }, (CHUNK / SR) * 1000)
  }
  function stopFile() {
    if (fileTimer.current) clearInterval(fileTimer.current)
    fileTimer.current = null
    setStreaming(false)
    setLevel(0)
  }

  function hangUp() {
    stopMic()
    stopFile()
    stopPlayback()
    ws.current?.close()
    ws.current = null
  }
  const sendText = () => {
    if (!text.trim() || ws.current?.readyState !== WebSocket.OPEN) return
    ws.current.send(JSON.stringify({ type: 'text', text }))
    setText('')
  }
  const online = status !== 'offline'
  const [label, dot] = STATUS[status]

  return (
    <div>
      <PageHeader title="Realtime Voice Agent" subtitle="A Vapi-style full-duplex voice agent over one WebSocket. Your mic streams 16 kHz PCM to the server, a voice activity detector decides when you have finished your turn, Whisper transcribes, the LLM streams tokens, and each sentence is spoken as soon as it is complete. Start talking while the agent speaks to interrupt it (barge-in)."
        concepts={['WebSockets', 'Streaming audio', 'Voice activity detection', 'Turn-taking', 'Barge-in', 'Streaming LLM', 'Sentence-level TTS', 'Latency budget']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-4 xl:col-span-2">
          <div className="flex flex-wrap items-center gap-3">
            {!online ? <button className="btn" onClick={connect}><PhoneCall className="h-4 w-4" />Connect</button>
              : <button className="btn bg-red-600 hover:bg-red-500" onClick={hangUp}><PhoneOff className="h-4 w-4" />Hang up</button>}
            <button className="btn-ghost" disabled={!online} onClick={micOn ? stopMic : startMic}>{micOn ? <><MicOff className="h-4 w-4" />Mute mic</> : <><Mic className="h-4 w-4" />Start mic</>}</button>
            <label className={`btn-ghost focus-within:ring-2 focus-within:ring-indigo-500 ${online && !streaming ? 'cursor-pointer' : 'pointer-events-none opacity-50'}`}><FileAudio className="h-4 w-4" />Stream an audio file
              <input type="file" accept="audio/*" className="sr-only" disabled={!online || streaming} onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) streamFile(f).catch(() => setError('Could not decode that audio file')) }} />
            </label>
            <button className="btn-ghost" disabled={!online} onClick={() => { ws.current?.send(JSON.stringify({ type: 'interrupt' })); if (playing.current.size) bargeIn() }}><Square className="h-4 w-4" />Interrupt</button>
            <span className="ml-auto flex items-center gap-2 text-sm"><span className={`h-2.5 w-2.5 rounded-full ${dot}`} />{label}</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded bg-slate-800"><div className="h-full bg-sky-400 transition-[width] duration-75" style={{ width: `${level * 100}%` }} /></div>
          <ErrorBox error={error} />
          <div className="max-h-[28rem] min-h-[12rem] space-y-3 overflow-y-auto text-sm">
            {!turns.length && !partial && <p className="text-slate-500">Connect, then talk, stream an audio file, or type below.</p>}
            {turns.map((t) => (
              <div key={t.id} className="space-y-2">
                <div className="ml-auto w-fit max-w-[80%] rounded-lg bg-slate-800/70 p-3">{t.user}</div>
                {(t.assistant || t.interrupted) && (
                  <div className="max-w-[85%] rounded-lg bg-indigo-600/15 p-3">
                    {t.assistant}{t.interrupted && <span className="ml-1 rounded bg-amber-500/20 px-1.5 text-xs text-amber-300">interrupted</span>}
                    {t.sources && <div className="mt-1 text-xs text-slate-500">Sources: {[...new Set(t.sources.map((s) => s.source))].join(', ')}</div>}
                    {t.metrics && <div className="mt-1 text-xs text-slate-500">STT {fmt(t.metrics.stt_ms)} · first token {fmt(t.metrics.first_token_ms)} · first audio {fmt(t.metrics.first_audio_ms)} · total {fmt(t.metrics.total_ms)}</div>}
                  </div>
                )}
              </div>
            ))}
            {partial && <div className="ml-auto w-fit max-w-[80%] rounded-lg border border-dashed border-slate-700 p-3 italic text-slate-400">{partial}…</div>}
          </div>
          <div className="flex gap-2">
            <input className="input" placeholder="Or type a message (also interrupts the agent)" value={text} disabled={!online} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && sendText()} />
            <button className="btn" disabled={!online || !text.trim()} onClick={sendText}><Send className="h-4 w-4" /></button>
          </div>
        </div>
        <div className="space-y-4">
          <div className="card space-y-3">
            <h2 className="font-medium">Agent settings</h2>
            <div><label className="label">Mode</label><select className="input" value={cfg.mode} onChange={(e) => setCfg({ ...cfg, mode: e.target.value })}><option value="rag">RAG over the knowledge base</option><option value="chat">Open conversation</option></select></div>
            <div><label className="label">LLM</label><ModelSelect models={models} value={cfg.model} onChange={(v) => setCfg({ ...cfg, model: v })} /></div>
            <div><label className="label">Text-to-speech</label><select className="input" value={cfg.tts} onChange={(e) => setCfg({ ...cfg, tts: e.target.value })}><option value="auto">Auto</option><option value="local">Local MMS-TTS</option><option value="openai">OpenAI tts-1</option></select></div>
            <div><label className="label">End of turn after {cfg.end_ms} ms of silence</label><input type="range" min={300} max={2000} step={100} className="w-full" value={cfg.end_ms} onChange={(e) => setCfg({ ...cfg, end_ms: Number(e.target.value) })} /></div>
          </div>
          <div className="card">
            <h2 className="mb-2 font-medium">Event stream</h2>
            <div className="max-h-72 space-y-1 overflow-y-auto font-mono text-[11px] text-slate-400">{log.length ? log.map((l, i) => <div key={i} className="truncate">{l}</div>) : 'No events yet'}</div>
          </div>
        </div>
      </div>
    </div>
  )
}
