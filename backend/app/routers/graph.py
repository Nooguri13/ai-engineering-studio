import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.graph import kg
from app.providers.llm import stream_chat
from app.rag.ingest import ingest_text
from app.rag.pipeline import build_messages, retrieve
from app.rag.vectorstore import get_vector_store

router = APIRouter(prefix="/api/graph", tags=["GraphRAG"])
SAMPLES = Path(__file__).resolve().parents[2] / "sample_data"

GRAPH_SYSTEM = (
    "You answer questions using a knowledge graph. The context lists reasoning paths and facts "
    "(subject relation object) with evidence. Follow the relations hop by hop, cite facts like [1], and give the "
    "final answer in the first sentence. If the facts do not contain the answer, say you don't know."
)
GLOBAL_SYSTEM = (
    "You answer broad questions about a whole document collection using summaries of the communities in its "
    "knowledge graph. Synthesise across communities and name the main themes."
)


class BuildReq(BaseModel):
    extractor: str = Field("rules", pattern="^(rules|llm)$")
    model: str | None = None


class QueryReq(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    hops: int = Field(4, ge=1, le=4)
    max_triples: int = Field(20, ge=1, le=60)
    strong_only: bool = True


class AskReq(QueryReq):
    mode: str = Field("local", pattern="^(local|global)$")
    model: str | None = None
    compare: bool = True
    k: int = Field(3, ge=1, le=10)


class BenchReq(BaseModel):
    k: int = Field(3, ge=1, le=10)
    hops: int = Field(4, ge=1, le=4)


def _needs_build():
    g = kg.get_graph()
    if g is None or (g.number_of_edges() == 0 and not g.graph.get("doc_ids")):
        kg.build()


@router.post("/build")
def build(req: BuildReq):
    if req.extractor == "llm" and (req.model or "echo:extractive").startswith("echo"):
        raise HTTPException(400, "LLM extraction needs a generative model (local, OpenAI or an open-source API).")
    try:
        return kg.build(req.extractor, req.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/load-samples")
def load_samples():
    """Ingest the Nimbus Labs multi-hop demo documents into the knowledge base, then rebuild the graph."""
    existing = {d["source"] for d in get_vector_store().documents()}
    added = [ingest_text(p.read_text(), p.name)["source"] for p in sorted((SAMPLES / "graph_docs").glob("*.md"))
             if p.name not in existing]
    return {"ingested": added, "graph": kg.build() if added or kg.is_stale() else kg.stats()}


@router.get("/stats")
def stats():
    return {**kg.stats(), "communities_detail": kg.communities()}


@router.get("/view")
def view(limit: int = 120, focus: str = ""):
    return kg.view(min(max(limit, 10), 300), [f for f in focus.split(",") if f])


@router.get("/entity/{name}")
def entity(name: str):
    try:
        return kg.entity(name)
    except KeyError as e:
        raise HTTPException(404, f"Unknown entity: {name}") from e


@router.post("/query")
def query(req: QueryReq):
    try:
        _needs_build()
        return kg.query(req.question, req.hops, req.max_triples, req.strong_only)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/ask")
def ask(req: AskReq):
    def gen():
        usage: dict = {}
        try:
            _needs_build()
            if req.mode == "global":
                ctx, system = kg.global_context(), GLOBAL_SYSTEM
                yield f"event: graph\ndata: {json.dumps({'mode': 'global', 'context': ctx, 'communities': kg.communities()})}\n\n"
            else:
                res = kg.query(req.question, req.hops, req.max_triples, req.strong_only)
                ctx, system = res["context"], GRAPH_SYSTEM
                yield f"event: graph\ndata: {json.dumps({'mode': 'local', **res})}\n\n"
            if req.compare:
                yield f"event: baseline\ndata: {json.dumps(retrieve(req.question, req.k))}\n\n"
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": f"Context:\n{ctx or '(no graph facts found)'}\n\nQuestion: {req.question}"}]
            for tok in stream_chat(msgs, req.model, feature="graphrag", usage=usage):
                yield f"event: token\ndata: {json.dumps(tok)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
        yield f"event: done\ndata: {json.dumps(usage)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/benchmark")
def benchmark(req: BenchReq):
    """Context recall on multi-hop questions: does the retrieved context contain the answer entity?"""
    load_samples()
    rows = []
    for item in json.loads((SAMPLES / "graph_eval.json").read_text()):
        ans = item["answer"].lower()
        g = kg.query(item["question"], req.hops)
        hits = retrieve(item["question"], req.k)
        vec_ctx = build_messages(item["question"], hits)[-1]["content"].lower()
        rows.append({**item, "graph_hit": ans in g["context"].lower(), "vector_hit": ans in vec_ctx,
                     "top_path": g["paths"][0]["text"] if g["paths"] else None,
                     "answer_in_top_path": bool(g["paths"]) and ans in g["paths"][0]["text"].lower(),
                     "seeds": [s["label"] for s in g["seeds"]], "vector_sources": [h["metadata"]["source"] for h in hits]})
    n = len(rows)
    return {"k": req.k, "hops": req.hops, "rows": rows,
            "graph_recall": round(sum(r["graph_hit"] for r in rows) / n, 3),
            "top_path_accuracy": round(sum(r["answer_in_top_path"] for r in rows) / n, 3),
            "vector_recall": round(sum(r["vector_hit"] for r in rows) / n, 3)}
