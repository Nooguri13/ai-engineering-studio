import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core import auth
from app.main import app

URL = "https://proj.supabase.co"
SECRET = "test-secret-that-is-long-enough-for-hs256"


@pytest.fixture
def client():
    s = get_settings()
    saved = s.auth_mode, s.supabase_url, s.supabase_jwt_secret, s.supabase_anon_key, s.auth_daily_model_calls
    s.auth_mode, s.supabase_url, s.supabase_jwt_secret, s.supabase_anon_key = "supabase", URL, SECRET, "anon-pub"
    yield TestClient(app)
    s.auth_mode, s.supabase_url, s.supabase_jwt_secret, s.supabase_anon_key, s.auth_daily_model_calls = saved


def token(sub: str, key=SECRET, alg="HS256", **over) -> str:
    claims = {"sub": sub, "email": f"{sub}@example.com", "aud": "authenticated", "role": "authenticated",
              "iss": f"{URL}/auth/v1", "exp": int(time.time()) + 3600, **over}
    return jwt.encode(claims, key, algorithm=alg, headers={"kid": "k1"} if alg != "HS256" else None)


def hdr(sub: str, **kw) -> dict:
    return {"Authorization": f"Bearer {token(sub, **kw)}"}


def test_sign_in_required_and_public_paths(client):
    assert client.get("/api/health").status_code == 200
    cfg = client.get("/api/auth/config").json()
    assert cfg == {"enabled": True, "supabase_url": URL, "anon_key": "anon-pub"}
    r = client.get("/api/system")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert client.get("/api/system", headers=hdr("alice")).status_code == 200
    me = client.get("/api/auth/me", headers=hdr("alice")).json()
    assert me["user"]["id"] == "alice" and me["user"]["email"] == "alice@example.com"
    # CORS preflight is not blocked
    pre = client.options("/api/system", headers={"Origin": "http://localhost:5173",
                                                 "Access-Control-Request-Method": "GET"})
    assert pre.status_code == 200


@pytest.mark.parametrize("bad", [
    {"key": "wrong-secret-wrong-secret-wrong-secret"},
    {"aud": "anon"},
    {"iss": "https://evil.supabase.co/auth/v1"},
    {"exp": int(time.time()) - 3600},
    {"role": "anon"},
])
def test_invalid_tokens_rejected(client, bad):
    assert client.get("/api/system", headers=hdr("alice", **bad)).status_code == 401
    assert client.get("/api/system", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401


def test_asymmetric_jwks_tokens(client, monkeypatch):
    priv = ec.generate_private_key(ec.SECP256R1())

    class Jwks:
        def get_signing_key_from_jwt(self, _):
            return type("K", (), {"key": priv.public_key()})()

    monkeypatch.setattr(auth, "_jwks", lambda url: Jwks())
    assert client.get("/api/auth/me", headers=hdr("bob", key=priv, alg="ES256")).json()["user"]["id"] == "bob"
    other = ec.generate_private_key(ec.SECP256R1())
    assert client.get("/api/auth/me", headers=hdr("bob", key=other, alg="ES256")).status_code == 401
    # unsigned tokens are rejected
    assert client.get("/api/auth/me", headers=hdr("bob", alg="none", key=None)).status_code == 401


def test_documents_and_usage_are_private(client):
    a, b = hdr("alice"), hdr("bob")
    r = client.post("/api/rag/text", json={"text": "Alice's private note: the vault code is 4471.",
                                           "source": "alice-note"}, headers=a)
    assert r.status_code == 200
    docs_a = client.get("/api/rag/documents", headers=a).json()
    doc = next(d for d in (docs_a if isinstance(docs_a, list) else docs_a["documents"]) if d["source"] == "alice-note")
    docs_b = client.get("/api/rag/documents", headers=b).json()
    assert "alice-note" not in str(docs_b)
    hits = client.post("/api/rag/search", json={"query": "vault code", "k": 4}, headers=b).json()
    assert "4471" not in str(hits)
    assert "4471" in str(client.post("/api/rag/search", json={"query": "vault code"}, headers=a).json())
    client.delete(f"/api/rag/documents/{doc['doc_id']}", headers=b)  # bob can't delete alice's doc
    assert "alice-note" in str(client.get("/api/rag/documents", headers=a).json())

    msg = {"messages": [{"role": "user", "content": "hi"}], "model": "echo:extractive"}
    assert client.post("/api/llm/chat", json=msg, headers=a).status_code == 200
    assert client.get("/api/costs/usage", headers=b).json()["total_calls"] == 0
    assert client.get("/api/costs/usage", headers=a).json()["total_calls"] >= 1


def test_daily_quota_per_user(client):
    get_settings().auth_daily_model_calls = 2
    msg = {"messages": [{"role": "user", "content": "hi"}], "model": "echo:extractive"}
    for _ in range(2):
        assert client.post("/api/llm/chat", json=msg, headers=hdr("carol")).status_code == 200
    r = client.post("/api/llm/chat", json=msg, headers=hdr("carol"))
    assert r.status_code == 429 and "Daily limit" in r.json()["detail"]
    assert client.post("/api/llm/chat", json=msg, headers=hdr("dave")).status_code == 200


def test_auth_off_is_single_user():
    assert get_settings().auth_mode == "off"
    c = TestClient(app)
    assert c.get("/api/system").status_code == 200
    assert c.get("/api/auth/config").json()["enabled"] is False


def test_model_arena_sees_signed_in_user(client):
    r = client.post("/api/llm/compare", json={"prompt": "hi", "models": ["echo:extractive", "echo:extractive"]},
                    headers=hdr("erin"))
    assert all("error" not in x for x in r.json()["results"])


def test_running_calls_hold_quota_slots(client):
    get_settings().auth_daily_model_calls = 1
    reset = auth._user.set({"id": "frank"})
    try:
        with auth.quota_slot():  # first call still running, usage not logged yet
            with pytest.raises(auth.QuotaExceeded):
                with auth.quota_slot():
                    pass
        with auth.quota_slot():  # slot released again
            pass
    finally:
        auth._user.reset(reset)


def test_streaming_chat_sees_signed_in_user(client):
    r = client.post("/api/rag/chat", json={"question": "what is rag?", "model": "echo:extractive"},
                    headers=hdr("gina"))
    assert "event: error" not in r.text and "event: done" in r.text


def test_speech_counts_against_quota(client):
    get_settings().auth_daily_model_calls = 0
    r = client.post("/api/audio/speak", json={"text": "hello"}, headers=hdr("hank"))
    assert r.status_code == 429


def test_voice_chat_keeps_answer_when_speech_quota_runs_out(client, monkeypatch):
    from app.routers import audio

    monkeypatch.setattr(audio, "transcribe", lambda *a, **k: {"text": "what is rag?"})
    def no_quota(*a, **k):
        raise auth.QuotaExceeded("Daily limit reached")
    monkeypatch.setattr(audio, "synthesize", no_quota)
    r = client.post("/api/audio/voice-chat", files={"file": ("a.wav", b"x")}, data={"model": "echo:extractive"},
                    headers=hdr("ivy"))
    assert r.status_code == 200 and r.json()["answer"] and "Daily limit" in r.json()["audio_error"]


def test_embedding_usage_does_not_count_toward_quota(client, monkeypatch):
    from app.core.storage import get_store, log_usage

    monkeypatch.setattr(auth.get_settings(), "auth_daily_model_calls", 1)
    token = auth._user.set({"id": "emb-user"})
    try:
        log_usage("embeddings", "text-embedding-3-small", "openai", 10, 0, 0.0, 1.0)
        with auth.quota_slot():
            pass
        assert get_store().count("usage", exclude_feature="embeddings") == 0
    finally:
        auth._user.reset(token)


def test_every_module_keeps_user_data_private(client):
    from app.multimodal import vision

    alice, bob = hdr("alice-int"), hdr("bob-int")
    text = "Nimbus Labs builds Orion. Orion runs on Kestrel. Kestrel was created by Maya Chen in Lisbon."
    r = client.post("/api/rag/text", json={"text": text, "source": "alice-notes.md"}, headers=alice)
    assert r.status_code == 200, r.text
    # GraphRAG: built from alice's documents only, stored in her folder
    assert client.post("/api/graph/build", json={"extractor": "rules"}, headers=alice).status_code == 200
    assert client.get("/api/graph/stats", headers=alice).json()["nodes"] > 0
    assert client.get("/api/graph/stats", headers=bob).json()["nodes"] == 0
    # Advanced RAG keyword search sees only the caller's chunks
    hits = client.post("/api/rag/advanced/search", json={"query": "Kestrel Lisbon", "mode": "bm25"}, headers=bob)
    assert hits.status_code == 200 and not hits.json()["results"]
    # LLMOps: a prompt alice saves is not in bob's registry
    r = client.post("/api/llmops/prompts", json={"name": "alice-only", "template": "Hi {name}"}, headers=alice)
    assert r.status_code == 200, r.text
    names = lambda h: {p["name"] for p in client.get("/api/llmops/prompts", headers=h).json()["prompts"]}  # noqa: E731
    assert "alice-only" in names(alice) and "alice-only" not in names(bob)
    # Fine-tuning: adapters and jobs are listed per user
    assert client.get("/api/finetune/adapters", headers=bob).json()["adapters"] == []
    assert client.get("/api/finetune/jobs", headers=bob).json()["jobs"] == []
    # Multimodal: separate galleries
    with _as("alice-int"):
        assert "users" in str(vision.get_gallery().dir)
        alice_dir = vision.get_gallery().dir
    with _as("bob-int"):
        assert vision.get_gallery().dir != alice_dir


def _as(uid: str):
    from contextlib import contextmanager

    @contextmanager
    def cm():
        reset = auth._user.set({"id": uid, "email": None, "anonymous": False})
        try:
            yield
        finally:
            auth._user.reset(reset)
    return cm()


def test_extension_zip_is_public_and_ws_accepts_bearer_subprotocol(client):
    assert client.get("/api/clipper/extension.zip").status_code in (200, 404)
    tok = token("ws-user")
    with client.websocket_connect("/api/voice/ws", subprotocols=[f"bearer.{tok}"]) as ws:
        assert ws.accepted_subprotocol == f"bearer.{tok}"
