import base64

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.audio.speech import synthesize, transcribe
from app.core.auth import QuotaExceeded
from app.rag.pipeline import answer_stream

router = APIRouter(prefix="/api/audio", tags=["Audio"])


class SpeakReq(BaseModel):
    text: str
    voice: str = "alloy"
    provider: str = "auto"


@router.post("/transcribe")
def stt(file: UploadFile = File(...), provider: str = Form("auto")):
    return transcribe(file.file.read(), file.filename or "audio.webm", provider)


@router.post("/speak")
def tts(req: SpeakReq):
    data, mime, meta = synthesize(req.text, req.voice, req.provider)
    return Response(content=data, media_type=mime, headers={"X-TTS-Model": meta["model"],
                                                           "X-TTS-Latency-Ms": str(meta["latency_ms"])})


@router.post("/voice-chat")
def voice_chat(file: UploadFile = File(...), model: str | None = Form(None), speak: bool = Form(True)):
    """Voice assistant pipeline: speech -> text -> RAG -> LLM -> speech (like Vapi/voice agents)."""
    stt_res = transcribe(file.file.read(), file.filename or "audio.webm")
    usage: dict = {}
    hits, stream = answer_stream(stt_res["text"] or "Hello", model, usage=usage, feature="voice-assistant")
    answer = "".join(stream).strip()
    out = {"transcript": stt_res, "answer": answer, "sources": hits, "llm_usage": usage}
    if speak and answer:
        try:
            data, mime, meta = synthesize(answer)
            out["audio"] = {"mime": mime, "b64": base64.b64encode(data).decode(), **meta}
        except QuotaExceeded as e:  # keep the answer that was already generated
            out["audio_error"] = str(e)
    return out
