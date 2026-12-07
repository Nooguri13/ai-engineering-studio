import time

from fastapi import APIRouter

from app.config import get_settings
from app.core import auth
from app.core.storage import get_store

router = APIRouter(prefix="/api/auth", tags=["Auth"])


@router.get("/config")
def config():
    """Public: tells the frontend whether sign-in is required and how to reach Supabase Auth."""
    s = get_settings()
    on = auth.enabled()
    return {"enabled": on, "supabase_url": s.supabase_url if on else None,
            "anon_key": s.supabase_anon_key if on else None}


@router.get("/me")
def me():
    if not auth.enabled():
        return {"user": None, "auth": False}
    limit = get_settings().auth_daily_model_calls
    used = get_store().count("usage", since=time.time() - 86400, exclude_feature="embeddings")
    return {"user": auth.current_user(), "auth": True, "quota": {"daily_model_calls": limit, "used_24h": used}}
