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
    # Browsers drop the socket unless the server echoes one of the subprotocols they offered (the auth token).
    offered = [p.strip() for p in ws.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
    await ws.accept(subprotocol=next((p for p in offered if p.startswith("bearer.")), None))
    await VoiceSession(ws).run()
