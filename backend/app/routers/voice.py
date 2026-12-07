from fastapi import APIRouter, WebSocket

from app.audio.realtime import VoiceSession

router = APIRouter(prefix="/api/voice", tags=["Realtime voice"])


@router.websocket("/ws")
async def voice_ws(ws: WebSocket):
    """Full-duplex voice agent: stream PCM16 mic audio in, receive transcripts, tokens and TTS audio out."""
    await ws.accept()
    await VoiceSession(ws).run()
