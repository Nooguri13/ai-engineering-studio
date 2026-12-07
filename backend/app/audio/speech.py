"""Speech-to-text (Whisper) and text-to-speech (OpenAI TTS or Hugging Face MMS-TTS)."""
import io
import threading
import time

import numpy as np

from app.audio.processing import SR, analyze, decode, to_wav
from app.config import get_settings
from app.core.auth import metered
from app.core.costs import AUDIO_PRICING
from app.core.storage import log_usage

_stt_model = None
_tts = None
_lock = threading.Lock()


def _local_whisper():
    global _stt_model
    with _lock:
        if _stt_model is None:
            from faster_whisper import WhisperModel

            _stt_model = WhisperModel(get_settings().local_stt_model, device="cpu", compute_type="int8")
    return _stt_model


@metered
def transcribe(data: bytes, filename: str = "audio.webm", provider: str = "auto") -> dict:
    return transcribe_audio(decode(data), provider)


def transcribe_audio(audio: np.ndarray, provider: str = "auto", log: bool = True) -> dict:
    """Transcribe 16 kHz mono float32 audio."""
    s = get_settings()
    start = time.perf_counter()
    stats = analyze(audio)
    use_openai = provider == "openai" or (provider == "auto" and s.openai_api_key)
    if use_openai:
        from openai import OpenAI

        f = io.BytesIO(to_wav(audio, SR))
        f.name = "audio.wav"
        text = OpenAI(api_key=s.openai_api_key).audio.transcriptions.create(model="whisper-1", file=f).text
        model, prov = "whisper-1", "openai"
        cost = stats["duration_s"] / 60 * AUDIO_PRICING["whisper-1"]["per_minute"]
        segments, language = [], None
    else:
        segs, info = _local_whisper().transcribe(audio, beam_size=1, vad_filter=True)
        segments = [{"start": round(x.start, 2), "end": round(x.end, 2), "text": x.text.strip()} for x in segs]
        text = " ".join(x["text"] for x in segments)
        model, prov, cost, language = f"faster-whisper-{s.local_stt_model}", "huggingface", 0.0, info.language
    latency = (time.perf_counter() - start) * 1000
    if log:
        log_usage("speech-to-text", model, prov, 0, 0, round(cost, 6), latency, audio_seconds=stats["duration_s"])
    return {"text": text.strip(), "segments": segments, "language": language, "model": model,
            "provider": prov, "cost_usd": round(cost, 6), "latency_ms": round(latency, 1), "audio": stats}


def _local_tts():
    global _tts
    with _lock:
        if _tts is None:
            from transformers import AutoTokenizer, VitsModel

            name = get_settings().local_tts_model
            _tts = (AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name))
    return _tts


@metered
def synthesize(text: str, voice: str = "alloy", provider: str = "auto") -> tuple[bytes, str, dict]:
    """Returns (audio_bytes, mime_type, meta)."""
    s = get_settings()
    text = text.strip()[:2000]
    start = time.perf_counter()
    use_openai = provider == "openai" or (provider == "auto" and s.openai_api_key)
    if use_openai:
        from openai import OpenAI

        resp = OpenAI(api_key=s.openai_api_key).audio.speech.create(model="tts-1", voice=voice, input=text)
        data, mime, model, prov = resp.content, "audio/mpeg", "tts-1", "openai"
        cost = len(text) / 1000 * AUDIO_PRICING["tts-1"]["per_1k_chars"]
    else:
        import torch

        tok, model_ = _local_tts()
        with _lock, torch.no_grad():
            wav = model_(**tok(text, return_tensors="pt")).waveform[0].numpy().astype(np.float32)
        data = to_wav(wav, model_.config.sampling_rate)
        mime, model, prov, cost = "audio/wav", s.local_tts_model, "huggingface", 0.0
    latency = (time.perf_counter() - start) * 1000
    log_usage("text-to-speech", model, prov, 0, 0, round(cost, 6), latency, characters=len(text))
    return data, mime, {"model": model, "provider": prov, "cost_usd": round(cost, 6), "latency_ms": round(latency, 1)}
