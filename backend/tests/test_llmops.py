"""LLMOps: prompt registry, tracing, two-tier semantic cache, A/B tests (builtin extractive model, no API keys)."""
from fastapi.testclient import TestClient

from app.llmops import abtest
from app.main import app

client = TestClient(app)
CTX = {"context": "Chroma is the default vector database.", "question": "Which vector database is the default?"}


def test_prompt_registry_versions_labels_and_diff():
    ps = {p["name"]: p for p in client.get("/api/llmops/prompts").json()["prompts"]}
    seed = ps["support-answer"]
    assert seed["labels"] == {"production": 1, "staging": 2} and seed["versions"][0]["variables"] == ["context", "question"]
    v = client.post("/api/llmops/prompts", json={"name": "test-prompt", "template": "Hi {name}"}).json()
    assert v["version"] == 1
    assert client.post("/api/llmops/prompts", json={"name": "test-prompt", "template": "Hello {name}!"}).json()["version"] == 2
    assert client.post("/api/llmops/prompts/test-prompt/labels", json={"label": "production", "version": 2}).json()["ok"]
    d = client.get("/api/llmops/prompts/test-prompt/diff?a=1&b=2").json()["diff"]
    assert "-Hi {name}" in d and "+Hello {name}!" in d
    assert client.post("/api/llmops/prompts", json={"name": "bad", "template": "{0}"}).status_code == 400
    assert client.post("/api/llmops/prompts/test-prompt/labels", json={"label": "x", "version": 9}).status_code == 404


def test_run_traces_and_cache_tiers():
    client.delete("/api/llmops/cache")
    body = {"name": "support-answer", "values": CTX, "model": "echo:extractive"}
    first = client.post("/api/llmops/run", json=body).json()
    assert first["cache"] is None and first["prompt_version"] == 1
    names = [s["name"] for s in first["trace"]["spans"]]
    assert names == ["prompt.resolve", "prompt.render", "cache.lookup", "llm.generate", "cache.store"]
    second = client.post("/api/llmops/run", json=body).json()
    assert second["cache"]["kind"] == "exact" and second["answer"] == first["answer"]
    para = {**body, "values": {**CTX, "question": "Which vector DB is the default one?"}}
    third = client.post("/api/llmops/run", json={**para, "threshold": 0.8}).json()
    assert third["cache"]["kind"] == "semantic" and 0.8 <= third["cache"]["similarity"] < 1
    assert client.post("/api/llmops/run", json={**para, "threshold": 1.0}).json()["cache"] is None
    staged = client.post("/api/llmops/run", json={**body, "label": "staging"}).json()
    assert staged["prompt_version"] == 2 and staged["cache"] is None  # different prompt text, different entry
    assert client.get("/api/llmops/cache").json()["hits"] >= 2
    t = client.get(f"/api/llmops/traces/{second['trace']['id']}").json()
    assert t["attrs"]["cache"] == "exact" and len(t["spans"]) == 3
    assert client.get("/api/llmops/traces").json()["traces"][0]["id"] == staged["trace"]["id"]
    bad = client.post("/api/llmops/run", json={**body, "values": {"question": "x"}})
    assert bad.status_code == 400 and "context" in bad.json()["detail"]
    assert client.get("/api/llmops/traces").json()["traces"][0]["status"] == "error"


def test_ab_test_and_bucketing():
    r = client.post("/api/llmops/abtest", json={"name": "support-answer", "version_a": 1, "version_b": 2,
                                                "model": "echo:extractive"}).json()
    assert r["n"] == len(abtest.load_dataset()) and set(r["summary"]) == {"A", "B"}
    assert r["ci95"][0] <= r["diff"] <= r["ci95"][1] and r["winner"] is None
    assert abtest.score("It is Chroma.", ["chroma"]) == 1.0
    diff, lo, hi = abtest.bootstrap_diff([0.0] * 20, [1.0] * 20)
    assert diff == lo == hi == 1.0
    arms = [abtest.assign(f"user{i}", "exp") for i in range(1000)]
    assert 430 < arms.count("A") < 570 and abtest.assign("user1", "exp") == arms[1]


def test_render_rejects_format_specs():
    import pytest
    from app.llmops import prompts
    with pytest.raises(ValueError):
        prompts.variables("{question:>99999999}")
    with pytest.raises(ValueError):
        prompts.variables("{question!r}")
