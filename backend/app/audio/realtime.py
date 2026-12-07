"""Real-time voice agent: streamed mic audio in, VAD turn-taking, streaming LLM, sentence-level TTS out, barge-in.

Protocol over one WebSocket:
  client -> server  binary: 16 kHz mono PCM16 little-endian audio frames (any length)
                    text:   {"type": "config", ...} | {"type": "text", "text": ...} | {"type": "interrupt"}
  server -> client  JSON events: ready, vad, partial, transcript, sources, token, audio, interrupt, done, error
"""
import asyncio
import base64
import contextvars
import json
import re
import threading
import time
from collections import deque

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from app.audio.processing import SR
from app.core.auth import metered
from app.audio.speech import synthesize, transcribe_audio
from app.config import get_settings
from app.providers.llm import stream_chat

FRAME = 480  # 30 ms at 16 kHz
FRAME_MS = 30
MAX_FLOOR_DB = -40.0  # noise floor cap, so speech heard during calibration still counts as speech
MAX_UTTERANCE_S = 30
PARTIAL_EVERY = 40  # frames (1.2 s) between partial transcripts
VOICES = {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
VOICE_RULES = ("You are speaking out loud in a real-time voice call. Reply in one to three short sentences of plain "
               "spoken English. Do not use markdown, lists, code or citation markers.")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|\n+")
_MARKDOWN = re.compile(r"[*#`_>|]+|\[\d+\]")


class VAD:
    """Energy VAD with an adaptive noise floor: speech = frame loudness well above the background level.

    The floor is a low percentile of recent between-turn frame levels, so it also learns steady noise that is loud from the start.
    """

    def __init__(self, end_ms: int = 700, start_frames: int = 4, margin_db: float = 15.0,
                 window_frames: int = 170, calibrate_frames: int = 10):
        self.end_ms, self.start_frames, self.margin_db = end_ms, start_frames, margin_db
        self.calibrate_frames = calibrate_frames
        self.levels: deque[float] = deque(maxlen=window_frames)
        self.floor = -60.0
        self.in_speech = False
        self._run = self._silence = 0

    def update(self, frame: np.ndarray) -> str | None:
        db = float(20 * np.log10(np.sqrt(np.mean(frame ** 2)) + 1e-9))
        if not self.in_speech:  # learn the floor only between turns, so long speech cannot raise it mid-turn
            self.levels.append(db)
        if len(self.levels) >= self.calibrate_frames:
            self.floor = min(max(float(np.percentile(self.levels, 10)), -90.0), MAX_FLOOR_DB)
        voiced = db > max(self.floor + self.margin_db, -50.0)
        if not self.in_speech:
            self._run = self._run + 1 if voiced else 0
            if self._run >= self.start_frames and len(self.levels) >= self.calibrate_frames:
                self.in_speech, self._silence = True, 0
                return "start"
        else:
            self._silence = 0 if voiced else self._silence + 1
            if self._silence * FRAME_MS >= self.end_ms:
                self.in_speech, self._run = False, 0
                return "end"
        return None


def split_sentences(buf: str, min_chars: int = 8) -> tuple[list[str], str]:
    """Cut complete sentences off the front of a token buffer so TTS can start before the LLM finishes."""
    out = []
    while m := _SENTENCE_END.search(buf):
        if len(buf[:m.start()].strip()) < min_chars:
            nxt = _SENTENCE_END.search(buf, m.end())
            if not nxt:
                break
            m = nxt
        out.append(buf[:m.start()].strip())
        buf = buf[m.end():]
    return [s for s in out if s], buf


def speakable(text: str) -> str:
    return re.sub(r"\s+", " ", _MARKDOWN.sub("", text)).strip()


class VoiceSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.cfg = {"mode": "rag", "model": None, "voice": "alloy", "tts": "auto", "stt": "auto", "end_ms": 700}
        self.vad = VAD()
        self.history: list[dict] = []
        self.utt: list[np.ndarray] = []
        self.preroll: deque[np.ndarray] = deque(maxlen=10)
        self.rem = np.zeros(0, dtype=np.float32)
        self.pending: np.ndarray | None = None
        self.turn: asyncio.Task | None = None
        self.turn_id = 0
        self.turn_audio: np.ndarray | None = None
        self.turn_spoke = False
        self.partial_task: asyncio.Task | None = None
        self.since_partial = 0
        self.stt_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()

    async def send(self, **event) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(event))

    async def run(self) -> None:
        await self.send(type="ready", sample_rate=SR, frame_ms=FRAME_MS, config=self.cfg)
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await self.on_audio(msg["bytes"])
                elif msg.get("text"):
                    await self.on_message(msg["text"])
        except WebSocketDisconnect:
            pass
        finally:
            for t in (self.turn, self.partial_task):
                if t and not t.done():
                    t.cancel()

    async def on_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return await self.send(type="error", message="Invalid JSON message")
        kind = msg.get("type")
        if kind == "config":
            err = self.configure(msg)
            await self.send(type="error", message=err) if err else await self.send(type="config", config=self.cfg)
        elif kind == "text" and str(msg.get("text", "")).strip():
            await self.interrupt()
            self.start_turn(text=str(msg["text"]).strip()[:1000])
        elif kind == "interrupt":
            await self.interrupt()

    def configure(self, msg: dict) -> str | None:
        has_key = bool(get_settings().openai_api_key)
        if msg.get("mode", self.cfg["mode"]) not in ("rag", "chat"):
            return "mode must be 'rag' or 'chat'"
        for k in ("tts", "stt"):
            v = msg.get(k, self.cfg[k])
            if v not in ("auto", "local", "openai"):
                return f"{k} must be auto, local or openai"
            if v == "openai" and not has_key:
                return f"Set OPENAI_API_KEY to use OpenAI for {k.upper()}"
        if msg.get("voice", self.cfg["voice"]) not in VOICES:
            return "Unknown voice"
        self.cfg.update({k: msg[k] for k in ("mode", "tts", "stt", "voice") if k in msg})
        if "model" in msg:
            self.cfg["model"] = str(msg["model"]) if msg["model"] else None
        if "end_ms" in msg:
            self.cfg["end_ms"] = self.vad.end_ms = int(min(max(int(msg["end_ms"]), 300), 2000))
        return None

    async def on_audio(self, data: bytes) -> None:
        pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        x = np.concatenate([self.rem, pcm])
        n = len(x) // FRAME
        self.rem = x[n * FRAME:]
        for frame in x[: n * FRAME].reshape(n, FRAME):
            ev = self.vad.update(frame)
            if ev == "start":
                self.utt, self.since_partial = [*self.preroll, frame], 0
                self.preroll.clear()
                await self.on_speech_start()
            elif self.vad.in_speech:
                self.utt.append(frame)
                self.since_partial += 1
                if self.since_partial >= PARTIAL_EVERY:
                    self.since_partial = 0
                    self.maybe_partial()
                if len(self.utt) * FRAME >= MAX_UTTERANCE_S * SR:
                    self.vad.in_speech = False
                    await self.on_speech_end()
            elif ev == "end":
                self.utt.append(frame)
                await self.on_speech_end()
            else:
                self.preroll.append(frame)

    async def on_speech_start(self) -> None:
        await self.send(type="vad", state="speech")
        if self.turn and not self.turn.done():
            if self.turn_spoke:
                await self.interrupt()
            else:  # the user only paused; merge with the utterance that was still being processed
                self.pending = self.turn_audio
                self.turn.cancel()
                await self.send(type="interrupt", turn=self.turn_id, merged=True)

    async def on_speech_end(self) -> None:
        await self.send(type="vad", state="silence")
        parts = ([self.pending] if self.pending is not None else []) + self.utt
        self.pending, self.utt = None, []
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        if len(audio) >= 0.25 * SR:
            self.start_turn(audio=audio)

    async def interrupt(self) -> None:
        if self.turn and not self.turn.done():
            self.turn.cancel()
            await self.send(type="interrupt", turn=self.turn_id, merged=False)
        self.pending = None

    def maybe_partial(self) -> None:
        if (self.partial_task and not self.partial_task.done()) or self.stt_lock.locked() or not self.utt:
            return
        self.partial_task = asyncio.create_task(self.partial(np.concatenate(self.utt)))

    async def partial(self, audio: np.ndarray) -> None:
        async with self.stt_lock:
            r = await asyncio.to_thread(transcribe_audio, audio, "local", False)
        if self.vad.in_speech and r["text"]:
            await self.send(type="partial", text=r["text"])

    def start_turn(self, audio: np.ndarray | None = None, text: str | None = None) -> None:
        self.turn_id += 1
        self.turn_audio, self.turn_spoke = audio, False
        self.turn = asyncio.create_task(self.respond(self.turn_id, audio, text))

    def build_messages(self, text: str) -> tuple[list[dict], list[dict]]:
        if self.cfg["mode"] == "rag":
            from app.rag.pipeline import build_messages, retrieve

            hits = retrieve(text)
            msgs = build_messages(text, hits, self.history)
            msgs[0]["content"] += "\n\n" + VOICE_RULES
            return msgs, hits
        return [{"role": "system", "content": VOICE_RULES}, *self.history[-6:], {"role": "user", "content": text}], []

    async def respond(self, turn: int, audio: np.ndarray | None, text: str | None) -> None:
        t0 = time.perf_counter()
        ms = lambda: round((time.perf_counter() - t0) * 1000)  # noqa: E731
        metrics: dict = {}
        reply = ""
        stop = threading.Event()
        speaker: asyncio.Task | None = None
        try:
            if audio is not None:
                async with self.stt_lock:
                    r = await asyncio.to_thread(metered(transcribe_audio), audio, self.cfg["stt"])
                text, metrics["stt_ms"] = r["text"], ms()
                await self.send(type="transcript", turn=turn, text=text, model=r["model"],
                                audio_s=round(len(audio) / SR, 2))
                if not text:
                    return
            else:
                await self.send(type="transcript", turn=turn, text=text, model="typed")
            msgs, hits = await asyncio.to_thread(self.build_messages, text)
            if hits:
                await self.send(type="sources", turn=turn, sources=[
                    {"source": h["metadata"]["source"], "score": round(h["score"], 3)} for h in hits])

            loop = asyncio.get_running_loop()
            tokens: asyncio.Queue = asyncio.Queue()
            sentences: asyncio.Queue = asyncio.Queue()
            usage: dict = {}

            def produce() -> None:
                try:
                    for piece in stream_chat(msgs, self.cfg["model"], max_tokens=200, feature="voice-agent",
                                             usage=usage, stop_event=stop):
                        if stop.is_set():
                            break
                        loop.call_soon_threadsafe(tokens.put_nowait, piece)
                except Exception as e:  # noqa: BLE001
                    loop.call_soon_threadsafe(tokens.put_nowait, e)
                finally:
                    loop.call_soon_threadsafe(tokens.put_nowait, None)

            async def speak() -> None:
                seq = 0
                while (sentence := await sentences.get()) is not None:
                    data, mime, meta = await asyncio.to_thread(synthesize, sentence, self.cfg["voice"], self.cfg["tts"])
                    metrics.setdefault("first_audio_ms", ms())
                    self.turn_spoke = True
                    await self.send(type="audio", turn=turn, seq=seq, text=sentence, mime=mime,
                                    b64=base64.b64encode(data).decode(), model=meta["model"],
                                    tts_ms=meta["latency_ms"])
                    seq += 1

            speaker = asyncio.create_task(speak())
            loop.run_in_executor(None, contextvars.copy_context().run, produce)  # keeps the user's quota
            buf = ""
            while (piece := await tokens.get()) is not None:
                if isinstance(piece, Exception):
                    raise piece
                metrics.setdefault("first_token_ms", ms())
                reply += piece
                buf += piece
                await self.send(type="token", turn=turn, text=piece)
                done, buf = split_sentences(buf)
                for s in done:
                    if s := speakable(s):
                        sentences.put_nowait(s)
            if s := speakable(buf):
                sentences.put_nowait(s)
            sentences.put_nowait(None)
            await speaker
            metrics["total_ms"] = ms()
            self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply.strip()}]
            await self.send(type="done", turn=turn, metrics=metrics, usage=usage)
        except asyncio.CancelledError:
            if self.turn_spoke and text:
                self.history += [{"role": "user", "content": text},
                                 {"role": "assistant", "content": reply.strip() + " (interrupted by the user)"}]
            raise
        except Exception as e:  # noqa: BLE001
            await self.send(type="error", turn=turn, message=str(e))
        finally:
            stop.set()
            if speaker and not speaker.done():
                speaker.cancel()
