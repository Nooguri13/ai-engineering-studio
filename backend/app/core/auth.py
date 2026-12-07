"""Supabase Auth: verify access tokens (JWTs) and scope every request to the signed-in user.

AUTH_MODE=off (default) keeps the single-user behaviour. AUTH_MODE=supabase requires a valid Supabase access
token on every /api request (except a few public paths) and stores the user id in a context variable that the
storage layers read, so documents, usage logs and classifiers are private per user.
"""
import hashlib
import re
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path

import jwt
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import get_settings

PUBLIC_PATHS = {"/api/health", "/api/auth/config", "/api/clipper/extension.zip"}
_user: ContextVar[dict | None] = ContextVar("user", default=None)


class AuthError(Exception):
    pass


class QuotaExceeded(Exception):
    pass


def enabled() -> bool:
    return get_settings().auth_mode == "supabase"


def current_user() -> dict | None:
    return _user.get()


def user_scope() -> str | None:
    """The user id that data must be filtered by, or None when auth is off (single shared workspace)."""
    if not enabled():
        return None
    u = _user.get()
    if u is None:
        raise AuthError("No signed-in user for this request")
    return u["id"]


def user_data_dir() -> Path:
    """Folder for files a module saves: data/ when auth is off, data/users/<id>/ for a signed-in user."""
    uid = user_scope()
    d = get_settings().data_dir
    if uid:
        safe = uid if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", uid) else hashlib.sha256(uid.encode()).hexdigest()
        d = d / "users" / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


@lru_cache
def _jwks(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{url}/auth/v1/.well-known/jwks.json", cache_keys=False, lifespan=600, timeout=5)


def verify_token(token: str) -> dict:
    s = get_settings()
    if not s.supabase_url:
        raise AuthError("AUTH_MODE=supabase needs SUPABASE_URL")
    url = s.supabase_url.rstrip("/")
    try:
        alg = jwt.get_unverified_header(token).get("alg")
        if alg == "HS256":
            if not s.supabase_jwt_secret:
                raise AuthError("Token uses the legacy HS256 secret but SUPABASE_JWT_SECRET is not set")
            key = s.supabase_jwt_secret
        elif alg in ("RS256", "ES256"):
            key = _jwks(url).get_signing_key_from_jwt(token).key
        else:
            raise AuthError(f"Unsupported token algorithm {alg!r}")
        claims = jwt.decode(token, key, algorithms=[alg], audience="authenticated", issuer=f"{url}/auth/v1",
                            options={"require": ["exp", "sub"]}, leeway=30)
    except jwt.PyJWTError as e:
        raise AuthError(f"Invalid access token: {e}") from e
    if claims.get("role") != "authenticated":
        raise AuthError("Token is not for a signed-in user")
    return {"id": claims["sub"], "email": claims.get("email"), "anonymous": bool(claims.get("is_anonymous"))}


def _token(scope: Scope) -> str | None:
    for k, v in scope.get("headers", []):
        if k == b"authorization" and v[:7].lower() == b"bearer ":
            return v[7:].decode()
    # Browsers can't set headers on WebSockets; they pass the token as a subprotocol "bearer.<jwt>".
    for k, v in scope.get("headers", []):
        if k == b"sec-websocket-protocol":
            for p in v.decode().split(","):
                if p.strip().startswith("bearer."):
                    return p.strip()[7:]
    return None


class AuthMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if (scope["type"] not in ("http", "websocket") or not enabled() or not scope["path"].startswith("/api")
                or scope["path"] in PUBLIC_PATHS or scope.get("method") == "OPTIONS"):
            return await self.app(scope, receive, send)
        token = _token(scope)
        try:
            if not token:
                raise AuthError("Sign in required")
            user = verify_token(token)
        except AuthError as e:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 4401, "reason": str(e)[:120]})
            return await JSONResponse({"detail": str(e)}, 401, {"WWW-Authenticate": "Bearer"})(scope, receive, send)
        reset = _user.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            _user.reset(reset)


_inflight: dict[str, int] = defaultdict(int)
_quota_lock = threading.Lock()


@contextmanager
def quota_slot():
    """Per-user daily cap on model calls, so one account can't run up the shared demo's bill or CPU.

    Calls still running hold a slot, so parallel requests can't all slip under the cap before usage is logged.
    """
    uid = user_scope()
    if uid is None:
        yield
        return
    from app.core.storage import get_store

    limit = get_settings().auth_daily_model_calls
    with _quota_lock:
        if get_store().count("usage", since=time.time() - 86400, exclude_feature="embeddings") + _inflight[uid] >= limit:
            raise QuotaExceeded(f"Daily limit of {limit} model calls reached for your account; try again tomorrow")
        _inflight[uid] += 1
    try:
        yield
    finally:
        with _quota_lock:
            _inflight[uid] -= 1
            if not _inflight[uid]:
                del _inflight[uid]


def metered(fn):
    """Count a provider/CPU-heavy call (e.g. speech) against the caller's daily quota."""
    @wraps(fn)
    def run(*args, **kwargs):
        with quota_slot():
            return fn(*args, **kwargs)
    return run
