"""End-to-end API tests. Uses local embeddings and the builtin extractive model (no API keys, no LLM download)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"


def test_system():
    r = client.get("/api/system").json()
    assert r["default_model"] == "echo:extractive"
    assert r["vector_store"]["backend"] == "chroma"


def test_rag_ingest_search_and_chat():
    r = client.post("/api/rag/load-samples").json()
    assert len(r["ingested"]) >= 4
    hits = client.post("/api/rag/search", json={"query": "What is Isolation Forest?", "k": 2}).json()["results"]
    assert hits and hits[0]["metadata"]["source"] == "classical_ml.md"
    with client.stream("POST", "/api/rag/chat", json={"question": "How does Whisper work?"}) as resp:
        body = "".join(resp.iter_text())
    assert "event: sources" in body and "event: done" in body
    emap = client.get("/api/rag/embedding-map", params={"query": "speech"}).json()
    assert len(emap["points"]) == client.get("/api/rag/documents").json()["chunks"]


def test_zero_shot_and_training():
    scores = client.post("/api/ml/classify/zero-shot", json={
        "text": "I was charged twice on my credit card", "labels": ["billing", "sports", "weather"]}).json()["scores"]
    assert scores[0]["label"] == "billing"
    ds = client.get("/api/ml/classify/sample-dataset").json()
    res = client.post("/api/ml/classify/train", json={"name": "t", "texts": ds["texts"], "labels": ds["labels"]}).json()
    assert res["accuracy"] >= 0.7
    pred = client.post("/api/ml/classify/predict", json={"name": "t", "texts": ["How do I reset my password?"]}).json()
    assert pred["predictions"][0]["label"] == "account"


def test_recommendations():
    cold = client.get("/api/ml/recs/user/new-user").json()
    assert cold["strategy"].startswith("cold-start")
    r = client.post("/api/ml/recs/interact", json={"user_id": "u1", "item_id": "item-10", "action": "like"}).json()
    assert r["strategy"].startswith("hybrid")
    assert any("audio" in i["tags"] or "speech" in i["tags"] for i in r["items"][:3])


def test_anomaly_detection():
    r = client.get("/api/ml/anomaly/sample").json()
    assert r["rows"] == 400 and 10 <= r["anomalies"] <= 30
    flagged = [x for x in r["results"] if x["anomaly"]]
    assert sum(x["values"]["amount"] > 500 for x in flagged) >= len(flagged) * 0.6
    texts = ["apple", "banana", "mango", "grape", "Kubernetes cluster autoscaling"]
    res = client.post("/api/ml/anomaly/text", json={"texts": texts, "threshold": 1.0}).json()["results"]
    assert max(res, key=lambda x: x["z"])["text"].startswith("Kubernetes")


@pytest.mark.parametrize("query,tool", [
    ("what is 12*(3+4)", "calculator"),
    ("recommend courses to learn about vector databases", "recommend"),
])
def test_agent_routing(query, tool):
    r = client.post("/api/agent", json={"query": query}).json()
    assert r["tool"] == tool
    if tool == "calculator":
        assert "84" in r["answer"]


def test_costs():
    est = client.post("/api/costs/estimate", json={"text": "hello world", "requests_per_day": 1000}).json()
    by_model = {e["model"]: e for e in est["estimates"]}
    assert by_model["gpt-4o"]["monthly"] > by_model["gpt-4o-mini"]["monthly"] > 0
    usage = client.get("/api/costs/usage").json()
    assert usage["total_calls"] >= 1


def test_prompt_lab():
    strategies = client.get("/api/llm/prompt-strategies").json()["strategies"]
    assert {s["id"] for s in strategies} >= {"zero-shot", "few-shot", "chain-of-thought"}
    r = client.post("/api/llm/prompt", json={"strategy": "few-shot", "input": "great!"}).json()
    assert r["rendered_messages"][-1]["content"].endswith("Text: great!\nSentiment:")


def test_review_edge_cases():
    from app.agent.router import _safe_eval
    assert _safe_eval("2000000**2") == 4 * 10**12
    assert _safe_eval("10**-40") == 1e-40
    with pytest.raises(ValueError):
        _safe_eval("0.001**-40")
    with pytest.raises(ValueError):
        _safe_eval("10**31")
    r = client.post("/api/ml/classify/predict", json={"name": "bad name", "texts": ["hi"]})
    assert r.status_code == 400
    r = client.post("/api/llm/compare", json={"prompt": "hi", "models": ["echo:extractive"] * 7})
    assert r.status_code != 422


def test_serves_built_frontend(tmp_path, monkeypatch):
    import importlib
    import app.main
    from app.config import get_settings
    from fastapi.testclient import TestClient
    (tmp_path / "index.html").write_text("<div id=root></div>")
    monkeypatch.setenv("STATIC_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        c = TestClient(importlib.reload(app.main).app)
        assert "id=root" in c.get("/").text and c.get("/api/health").status_code == 200
    finally:
        monkeypatch.delenv("STATIC_DIR")
        get_settings.cache_clear()
        importlib.reload(app.main)


def test_rejects_unconfigured_local_model(monkeypatch):
    import pytest
    from app.config import get_settings
    from app.providers.llm import stream_chat
    monkeypatch.setattr(get_settings(), "enable_local_llm", True)
    with pytest.raises(ValueError, match="Unknown local model"):
        list(stream_chat([{"role": "user", "content": "hi"}], "local:someone/huge-model"))
    r = client.post("/api/llm/chat", json={"messages": [{"role": "user", "content": "hi"}], "model": "local:someone/huge-model"})
    assert r.status_code == 400
