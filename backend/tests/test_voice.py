import pytest
import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.audio.processing import SR
from app.audio.realtime import FRAME, VAD, split_sentences, speakable
from app.audio.speech import synthesize
from app.main import app

client = TestClient(app)


def pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def speech(text: str) -> np.ndarray:
    data, _, _ = synthesize(text, provider="local")
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    assert sr == SR
    return audio


def events_until(ws, kind: str, limit: int = 200) -> list[dict]:
    out = []
    for _ in range(limit):
        out.append(ws.receive_json())
        if out[-1]["type"] in (kind, "error"):
            return out
    raise AssertionError(f"no {kind} event")


def test_vad_detects_start_and_end():
    vad = VAD(end_ms=300)
    rng = np.random.default_rng(0)
    quiet = [rng.normal(0, 0.001, FRAME).astype(np.float32) for _ in range(30)]
    tone = [0.3 * np.sin(np.arange(FRAME) * 0.2).astype(np.float32) for _ in range(20)]
    evs = [vad.update(f) for f in quiet + tone + quiet]
    assert evs.count("start") == 1 and evs.count("end") == 1
    assert evs.index("start") == 30 + 3 and evs.index("end") > 50


def test_vad_learns_steady_noise_from_the_start():
    vad = VAD(end_ms=300)
    rng = np.random.default_rng(1)
    noise = lambda n: [rng.normal(0, 0.0126, FRAME).astype(np.float32) for _ in range(n)]  # noqa: E731  ~-38 dBFS
    tone = [0.3 * np.sin(np.arange(FRAME) * 0.2).astype(np.float32) for _ in range(20)]
    evs = [vad.update(f) for f in noise(40) + tone + noise(30)]
    assert evs.count("start") == 1 and evs.count("end") == 1
    assert 40 <= evs.index("start") < 45 and evs.index("end") > 60


def test_vad_keeps_speech_at_the_very_start():
    vad = VAD(end_ms=300)
    quiet = [np.zeros(FRAME, dtype=np.float32) for _ in range(20)]
    tone = [0.3 * np.sin(np.arange(FRAME) * 0.2).astype(np.float32) for _ in range(20)]
    evs = [vad.update(f) for f in tone + quiet]
    assert evs.count("start") == 1 and evs.count("end") == 1 and evs.index("start") < 10


def test_vad_does_not_end_long_speech():
    vad = VAD(end_ms=300)
    quiet = [np.zeros(FRAME, dtype=np.float32) for _ in range(30)]
    tone = [0.3 * np.sin(np.arange(FRAME) * 0.2).astype(np.float32) for _ in range(250)]  # 7.5 s
    evs = [vad.update(f) for f in quiet + tone + quiet]
    assert evs.count("start") == 1 and evs.count("end") == 1 and evs.index("end") > 280


def test_sentence_splitting_and_cleanup():
    done, rest = split_sentences("Hi. RAG retrieves context first. Then the model")
    assert done == ["Hi. RAG retrieves context first."] and rest == "Then the model"
    assert speakable("**Vectors** are stored [1] in `Chroma`") == "Vectors are stored in Chroma"


def test_spoken_turn_streams_transcript_tokens_and_audio():
    silence = np.zeros(SR // 2, dtype=np.float32)
    audio = np.concatenate([silence, speech("What is a vector database?"), silence, silence])
    with client.websocket_connect("/api/voice/ws") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "config", "mode": "chat", "tts": "local", "stt": "local", "end_ms": 500})
        assert ws.receive_json()["type"] == "config"
        for i in range(0, len(audio), 1600):
            ws.send_bytes(pcm16(audio[i:i + 1600]))
        evs = events_until(ws, "done")
    kinds = [e["type"] for e in evs]
    assert kinds.index("vad") < kinds.index("transcript") < kinds.index("token") < kinds.index("audio")
    transcript = next(e for e in evs if e["type"] == "transcript")["text"].lower()
    assert "vector" in transcript
    audio_ev = next(e for e in evs if e["type"] == "audio")
    assert audio_ev["mime"] == "audio/wav" and len(audio_ev["b64"]) > 1000
    metrics = evs[-1]["metrics"]
    assert metrics["stt_ms"] <= metrics["first_token_ms"] <= metrics["first_audio_ms"] <= metrics["total_ms"]


def test_barge_in_cancels_the_reply():
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "config", "mode": "chat", "tts": "local"})
        ws.receive_json()
        ws.send_json({"type": "text", "text": "Explain embeddings"})
        events_until(ws, "audio")
        ws.send_json({"type": "interrupt"})
        evs = events_until(ws, "interrupt")
        assert evs[-1]["turn"] == 1 and evs[-1]["merged"] is False
        ws.send_json({"type": "text", "text": "Thanks"})
        evs = events_until(ws, "done")
        assert all(e.get("turn") == 2 for e in evs if e["type"] in ("token", "audio", "done"))


def test_config_validation():
    with client.websocket_connect("/api/voice/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "config", "mode": "sing"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "config", "tts": "openai"})
        assert "OPENAI_API_KEY" in ws.receive_json()["message"]
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"


def test_rejects_cross_site_origin():
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/api/voice/ws", headers={"origin": "https://evil.example"}):
            pass
    assert e.value.code == 1008
    with client.websocket_connect("/api/voice/ws", headers={"origin": "http://localhost:5173"}) as ws:
        assert ws.receive_json()["type"] == "ready"
