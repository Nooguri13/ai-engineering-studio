"""Advanced retrieval: BM25, RRF fusion, cross-encoder reranking, MMR and the preset benchmark."""
from fastapi.testclient import TestClient

from app.main import app
from app.rag import advanced

client = TestClient(app)


def test_bm25_prefers_rare_matching_terms():
    docs = [advanced.tokenize(t) for t in ["the cat sat on the mat", "QLoRA fine-tunes quantized models", "cats and dogs"]]
    scores = advanced.BM25(docs).scores(advanced.tokenize("What is QLoRA?"))
    assert scores.argmax() == 1 and scores[0] == 0


def test_rrf_rewards_agreement():
    a = [{"id": "x", "text": "", "metadata": {}}, {"id": "y", "text": "", "metadata": {}}]
    b = [{"id": "y", "text": "", "metadata": {}}, {"id": "z", "text": "", "metadata": {}}]
    fused = advanced.rrf({"vector": a, "bm25": b})
    assert fused[0]["id"] == "y" and fused[0]["ranks"] == {"vector": 2, "bm25": 1}


def test_search_pipeline_and_llm_steps_skipped_without_llm():
    client.post("/api/rag/load-samples")
    res = client.post("/api/rag/advanced/search", json={
        "query": "What is QLoRA?", "mode": "hybrid", "k": 3, "rerank": True, "mmr": True, "hyde": True}).json()
    steps = [s["step"] for s in res["trace"]]
    assert steps[0] == "LLM query steps skipped"
    assert {"Vector search", "BM25 keyword search", "Reciprocal Rank Fusion", "Cross-encoder rerank",
            "MMR diversification"} <= set(steps)
    assert len(res["results"]) == 3 and "rerank_score" in res["results"][0]
    keyword = client.post("/api/rag/advanced/search", json={"query": "QLoRA", "mode": "bm25", "k": 1}).json()
    assert "qlora" in keyword["results"][0]["text"].lower()


def test_category_filter_applies_to_bm25():
    assert client.post("/api/rag/advanced/search", json={
        "query": "QLoRA", "mode": "bm25", "category": "no-such-category"}).json()["results"] == []


def test_benchmark_hybrid_beats_single_retrievers():
    rows = {r["preset"]: r for r in client.post("/api/rag/advanced/benchmark", json={
        "presets": ["vector", "bm25", "hybrid"]}).json()["rows"]}
    assert rows["hybrid"]["mrr"] >= max(rows["vector"]["mrr"], rows["bm25"]["mrr"])


def test_advanced_chat_streams_trace_and_sources():
    with client.stream("POST", "/api/rag/advanced/chat", json={"query": "What is pgvector?"}) as resp:
        body = "".join(resp.iter_text())
    assert "event: trace" in body and "event: sources" in body and "event: done" in body
