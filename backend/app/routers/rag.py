import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.evals.guardrails import check_history, check_input, check_output
from app.graph import kg
from app.rag.ingest import extract_text, ingest_text
from app.rag.pipeline import answer_stream, retrieve
from app.rag.vectorstore import get_vector_store

router = APIRouter(prefix="/api/rag", tags=["RAG"])
SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_data" / "docs"


class TextDoc(BaseModel):
    text: str
    source: str = "pasted-text"


class SearchReq(BaseModel):
    query: str
    k: int = 4
    category: str | None = None


class ChatReq(BaseModel):
    question: str
    model: str | None = None
    history: list[dict] = []
    k: int = 4
    category: str | None = None
    guardrails: bool = False


BLOCKED_REPLY = "This request was blocked by the prompt-injection guardrail."


@router.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    texts = []
    for f in files:
        try:
            texts.append((extract_text(f.filename, await f.read()), f.filename))
        except ValueError as e:
            raise HTTPException(400, f"{f.filename}: {e}") from e
    results = [await run_in_threadpool(ingest_text, text, name) for text, name in texts]
    return {"ingested": results}


@router.post("/text")
def add_text(doc: TextDoc):
    return ingest_text(doc.text, doc.source)


@router.post("/load-samples")
def load_samples():
    existing = {d["source"] for d in get_vector_store().documents()}
    out = [ingest_text(p.read_text(), p.name) for p in sorted(SAMPLE_DIR.glob("*.md")) if p.name not in existing]
    return {"ingested": out, "skipped": len(existing)}


@router.get("/documents")
def documents():
    return {"documents": get_vector_store().documents(), "chunks": get_vector_store().count()}


@router.delete("/documents/{doc_id}")
def delete(doc_id: str):
    store = get_vector_store()
    source = next((d["source"] for d in store.documents() if d["doc_id"] == doc_id), None)
    store.delete_doc(doc_id)
    if source:
        kg.remove_source(source)
    return {"deleted": doc_id}


@router.post("/search")
def search(req: SearchReq):
    return {"results": retrieve(req.query, req.k, req.category)}


@router.post("/chat")
def chat_stream(req: ChatReq):
    def gen():
        usage: dict = {}
        question, history = req.question, req.history
        if req.guardrails:
            guard = check_input(question)
            yield f"event: guardrails\ndata: {json.dumps(guard)}\n\n"
            if guard["blocked"]:
                yield f"event: token\ndata: {json.dumps(BLOCKED_REPLY)}\n\n"
                yield f"event: done\ndata: {json.dumps(usage)}\n\n"
                return
            question, history = guard["redacted"], check_history(req.history[-12:])
        hits, stream = answer_stream(question, req.model, history, req.k, req.category, usage)
        yield f"event: sources\ndata: {json.dumps(hits)}\n\n"
        answer = []
        try:
            for tok in stream:
                answer.append(tok)
                yield f"event: token\ndata: {json.dumps(tok)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
        if req.guardrails:
            yield f"event: output_guardrails\ndata: {json.dumps(check_output(''.join(answer)))}\n\n"
        yield f"event: done\ndata: {json.dumps(usage)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/embedding-map")
def embedding_map(query: str | None = None):
    """2-D PCA projection of every chunk embedding (and optionally a query) for visualization."""
    from app.providers.embeddings import embed_texts

    chunks = get_vector_store().all_chunks()
    if len(chunks) < 3:
        return {"points": [], "query": None}
    X = np.array([c["embedding"] for c in chunks], dtype=np.float32)
    mean = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    proj = (X - mean) @ vt[:2].T
    points = [{"x": float(p[0]), "y": float(p[1]), "source": c["metadata"]["source"],
               "category": c["metadata"].get("category", ""), "text": c["text"][:160]}
              for p, c in zip(proj, chunks)]
    q = None
    if query:
        qp = (embed_texts([query])[0] - mean) @ vt[:2].T
        q = {"x": float(qp[0]), "y": float(qp[1]), "text": query}
    return {"points": points, "query": q}
