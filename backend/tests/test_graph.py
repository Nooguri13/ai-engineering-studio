"""GraphRAG: rule-based triple extraction, graph build, entity linking and multi-hop retrieval."""
from fastapi.testclient import TestClient

from app.graph import kg
from app.main import app

client = TestClient(app)


def test_rule_based_extraction_finds_relations():
    chunk = {"text": "Maya Chen reports to Raj Patel. The Vision Lab is located in Austin.", "metadata": {"source": "t.md"}}
    triples = {(t["subject"], t["relation"], t["object"]) for t in kg.extract_rule_based([chunk]) if not t["weak"]}
    assert ("Maya Chen", "reports to", "Raj Patel") in triples
    assert ("Vision Lab", "is located in", "Austin") in triples


def test_build_and_multi_hop_query():
    built = client.post("/api/graph/load-samples").json()["graph"]
    assert built["nodes"] > 10 and built["strong_edges"] > 10 and built["communities"] >= 2
    res = client.post("/api/graph/query", json={"question": "In which city is the lab of Maya Chen's manager?"}).json()
    assert res["seeds"][0]["label"] == "Maya Chen"
    assert "Austin" in res["context"] and res["paths"]
    ent = client.get("/api/graph/entity/Raj Patel").json()
    assert {"heads", "reports to"} <= {r["relation"] for r in ent["relations"]}
    assert client.get("/api/graph/entity/nobody").status_code == 404
    view = client.get("/api/graph/view?limit=50").json()
    assert view["nodes"] and all({"x", "y", "community"} <= set(n) for n in view["nodes"])


def test_benchmark_graph_beats_vector_on_multi_hop():
    r = client.post("/api/graph/benchmark", json={"k": 3}).json()
    assert r["graph_recall"] > r["vector_recall"]


def test_ask_streams_graph_and_baseline():
    with client.stream("POST", "/api/graph/ask", json={"question": "Which model does the project led by Leo Garcia use?"}) as resp:
        body = "".join(resp.iter_text())
    assert "event: graph" in body and "event: baseline" in body and "event: done" in body
    with client.stream("POST", "/api/graph/ask", json={"question": "What are the main themes?", "mode": "global", "compare": False}) as resp:
        assert "Community 1" in "".join(resp.iter_text())


def test_llm_extraction_requires_generative_model():
    assert client.post("/api/graph/build", json={"extractor": "llm"}).status_code == 400


def test_deleting_a_document_prunes_only_its_facts():
    client.post("/api/graph/load-samples")
    before = kg.get_graph().number_of_edges()
    doc = next(d for d in client.get("/api/rag/documents").json()["documents"] if d["source"] == "maya_chen.md")
    client.delete(f"/api/rag/documents/{doc['doc_id']}")
    g = kg.get_graph()
    assert 0 < g.number_of_edges() < before and doc["doc_id"] not in g.graph["doc_ids"]
    assert all(doc["doc_id"] not in d["docs"] for *_, d in g.edges(data=True))
    assert kg.is_stale() is False
    client.post("/api/rag/text", json={"text": "Zara Okoye leads Project Comet.", "source": "zara.md"})
    assert kg.is_stale() is True
    client.post("/api/graph/load-samples")
    assert kg.is_stale() is False


def test_deleting_duplicate_keeps_evidence_for_remaining_copy():
    text = "Maya Chen works at Nimbus Labs."
    ids = [client.post("/api/rag/text", json={"text": text}).json()["doc_id"] for i in range(2)]
    client.post("/api/graph/build", json={"extractor": "rules"})
    client.delete(f"/api/rag/documents/{ids[0]}")
    g = kg.get_graph()
    assert g.number_of_edges() and all(d["evidence"] for *_, d in g.edges(data=True))
    assert client.post("/api/graph/query", json={"question": "Where does Maya Chen work?"}).status_code == 200
    client.delete(f"/api/rag/documents/{ids[1]}")


def test_deleting_a_document_drops_a_relation_only_it_stated():
    a = client.post("/api/rag/text", json={"text": "Iris Novak works at Helix Labs.", "source": "a.md"}).json()["doc_id"]
    b = client.post("/api/rag/text", json={"text": "Iris Novak founded Helix Labs.", "source": "b.md"}).json()["doc_id"]
    client.post("/api/graph/build", json={"extractor": "rules"})
    edge = lambda: next(d for x, y, d in kg.get_graph().edges(data=True) if "iris" in x and "helix" in y)  # noqa: E731
    assert {"works at", "founded"} <= set(edge()["relation"].split("; "))
    client.delete(f"/api/rag/documents/{a}")
    assert edge()["relation"] == "founded"
    client.delete(f"/api/rag/documents/{b}")
