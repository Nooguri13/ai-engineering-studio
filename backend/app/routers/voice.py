from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket

from app.audio.realtime import VoiceSession
from app.config import get_settings

router = APIRouter(prefix="/api/voice", tags=["Realtime voice"])


def origin_allowed(ws: WebSocket) -> bool:
    """Browsers do not apply CORS to WebSockets, so reject pages from other sites (cross-site WebSocket hijacking)."""
    origin = ws.headers.get("origin")
    if not origin:  # non-browser clients
        return True
    return origin in get_settings().cors_origins or urlparse(origin).netloc == ws.headers.get("host")


@router.websocket("/ws")
async def voice_ws(ws: WebSocket):
    """Full-duplex voice agent: stream PCM16 mic audio in, receive transcripts, tokens and TTS audio out."""
    if not origin_allowed(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    await VoiceSession(ws).run()
