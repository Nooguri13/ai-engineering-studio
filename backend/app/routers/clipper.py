"""Backend for the Chrome extension: save web pages into the knowledge base, summarize and ask questions about them."""
import hashlib
import io
import re
import threading
import zipfile
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, field_validator

from app.evals.guardrails import detect_pii, redact
from app.graph import kg
from app.providers.embeddings import embed_texts
from app.providers.llm import chat
from app.rag.ingest import ingest_text
from app.rag.vectorstore import get_vector_store

router = APIRouter(prefix="/api/clipper", tags=["Chrome extension"])
EXTENSION_DIR = Path(__file__).resolve().parents[3] / "extension"
MAX_SAVE_CHARS = 200_000
MAX_SUMMARY_CHARS = 60_000
MAP_CHUNK_CHARS = 3_500
STYLES = {
    "tldr": "Write a 2-3 sentence TL;DR.",
    "bullets": "List the 5-7 most important points as short bullet points.",
    "eli5": "Explain the main idea in simple words a beginner would understand, in one short paragraph.",
    "study": "Write concise study notes (bullet points), then 3 quiz questions with answers.",
}
PREFIXES = {"page": "[page] ", "selection": "[selection] ", "summary": "[summary] "}  # every clip has one, so titles cannot spoof a kind
_SAVE_LOCK = threading.Lock()  # ingest + replace must not interleave for the same URL
_SECRET_PARAM = re.compile(r"token|sig|secret|key|auth|pass|credential|code|session|x-amz-|x-goog-", re.I)


def _mask(value: str) -> str:
    """Replace a possible credential with a short fingerprint: hidden, but distinct values stay distinct URLs."""
    return "~" + hashlib.sha256(value.encode()).hexdigest()[:10] if value else value


def clean_url(url: str) -> str:
    """Mask query values that may be credentials (signed URLs, OAuth codes) before the URL is stored or shown."""
    parts = urlsplit(url)
    query = [(k, _mask(v) if _SECRET_PARAM.search(k) else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    route = parts.fragment if parts.fragment[:1] in ("/", "!") and "=" not in parts.fragment else ""  # SPA routes only
    return urlunsplit(parts._replace(query=urlencode(query), fragment=route))


class PageIn(BaseModel):
    url: str = Field(max_length=2048)
    title: str = Field(default="", max_length=500)
    text: str = Field(max_length=2_000_000)

    @field_validator("url")
    @classmethod
    def http_url(cls, v: str) -> str:
        if not re.match(r"https?://\S+$", v):
            raise ValueError("url must be an http(s) URL")
        return v


class SaveReq(PageIn):
    selection: bool = False
    redact_pii: bool = True


class SummarizeReq(PageIn):
    style: Literal["tldr", "bullets", "eli5", "study"] = "tldr"
    model: str | None = None
    save: bool = False


class AskReq(PageIn):
    question: str = Field(min_length=1, max_length=2000)
    model: str | None = None
    k: int = Field(default=4, ge=1, le=8)


def _source(kind: str, title: str, url: str) -> str:
    return f"{PREFIXES[kind]}{(title.strip() or url)[:120]} <{url}>"


def _kind(source: str) -> str:
    return next((k for k, p in PREFIXES.items() if source.startswith(p)), "")


def _save(kind: str, title: str, url: str, text: str, redact_pii: bool = True) -> dict:
    url = clean_url(url)
    text = text.strip()
    truncated = len(text) > MAX_SAVE_CHARS
    text = text[:MAX_SAVE_CHARS]
    entities = detect_pii(text) if redact_pii else []
    if entities:
        text = redact(text, entities)
    if not text:
        raise HTTPException(400, "No text to save")
    with _SAVE_LOCK:
        source = _source(kind, title, url)
        try:
            out = ingest_text(f"{title.strip()}\n{url}\n\n{text}", source)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        old: list[str] = []
        if kind != "selection":  # re-clipping a page or summary replaces the old copy instead of duplicating it
            store = get_vector_store()
            for d in store.documents():
                if d["doc_id"] != out["doc_id"] and d["source"].endswith(f"<{url}>") and _kind(d["source"]) == kind:
                    store.delete_doc(d["doc_id"])
                    old.append(d["doc_id"])
        _refresh_graph(old)
    return {**out, "kind": kind, "replaced": len(old), "redactions": len(entities), "truncated": truncated}


def _refresh_graph(old_ids: list[str]) -> None:
    """A re-clipped page replaces its old copy: rebuild a rule-based graph so the new copy's facts are in it;
    an LLM-built graph only drops the old copy's facts (rebuilding it costs LLM calls) until the user rebuilds."""
    g = kg.get_graph()
    if g is None or not set(old_ids) & set(g.graph.get("doc_ids", [])):
        return
    for doc_id in old_ids:
        kg.remove_doc(doc_id)
    if g.graph.get("extractor", "rules") == "rules":
        try:
            kg.build("rules")
        except Exception:  # noqa: BLE001 - the clip is saved; the graph just shows as stale until rebuilt
            pass


def _add_usage(total: dict, r) -> None:
    total.update(model=r.model, provider=r.provider)
    for k in ("input_tokens", "output_tokens", "cost_usd", "latency_ms"):
        total[k] = round(total.get(k, 0) + getattr(r, k), 6)


@router.post("/page")
def save_page(req: SaveReq):
    return _save("selection" if req.selection else "page", req.title, req.url, req.text, req.redact_pii)


@router.post("/summarize")
def summarize(req: SummarizeReq):
    """Stuff short pages into one prompt; map-reduce long ones (summarize chunks, then summarize the summaries)."""
    text = req.text.strip()[:MAX_SUMMARY_CHARS]
    if len(text) < 50:
        raise HTTPException(400, "Not enough text on this page to summarize")
    splitter = RecursiveCharacterTextSplitter(chunk_size=MAP_CHUNK_CHARS, chunk_overlap=200)
    chunks = splitter.split_text(text)
    usage: dict = {}
    system = "You summarize web pages accurately. Use only facts from the provided text."
    if len(chunks) > 1:
        notes = []
        for i, c in enumerate(chunks):
            r = chat([{"role": "system", "content": system},
                      {"role": "user", "content": f"Context: part {i + 1}/{len(chunks)} of \"{req.title}\":\n\n{c}\n\n"
                                                  "Question: Summarize this part in 3-4 sentences."}],
                     req.model, temperature=0.2, max_tokens=200, feature="clipper-map")
            _add_usage(usage, r)
            notes.append(r.text)
        text = "\n\n".join(f"Part {i + 1}: {n}" for i, n in enumerate(notes))
    r = chat([{"role": "system", "content": system},
              {"role": "user", "content": f"Title: {req.title}\nURL: {req.url}\n\nContext:\n{text}\n\nQuestion: {STYLES[req.style]}"}],
             req.model, temperature=0.2, max_tokens=500, feature="clipper-summarize")
    _add_usage(usage, r)
    saved = _save("summary", req.title, req.url, r.text)["doc_id"] if req.save and r.text.strip() else None
    return {"summary": r.text, "strategy": "map_reduce" if len(chunks) > 1 else "stuff", "chunks": len(chunks),
            "truncated": len(req.text.strip()) > MAX_SUMMARY_CHARS, "usage": usage, "saved": saved}


@router.post("/ask")
def ask(req: AskReq):
    """Answer a question about the current page without saving it: embed the page's chunks and retrieve in memory."""
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120).split_text(req.text[:MAX_SAVE_CHARS])
    if not chunks:
        raise HTTPException(400, "No text on this page")
    vecs = embed_texts([req.question] + chunks)
    scores = vecs[1:] @ vecs[0]
    top = sorted(range(len(chunks)), key=lambda i: -scores[i])[: req.k]
    context = "\n\n".join(f"[{n + 1}] {chunks[i]}" for n, i in enumerate(top))
    r = chat([{"role": "system", "content": "Answer the question using only the page excerpts. "
                                            "If they do not contain the answer, say so."},
              {"role": "user", "content": f"Page: {req.title}\n\nContext:\n{context}\n\nQuestion: {req.question}"}],
             req.model, temperature=0.2, max_tokens=400, feature="clipper-ask")
    usage: dict = {}
    _add_usage(usage, r)
    return {"answer": r.text, "excerpts": [{"text": chunks[i], "score": round(float(scores[i]), 3)} for i in top],
            "usage": usage}


@router.get("/clips")
def clips():
    out = []
    for d in get_vector_store().documents():
        m = re.search(r"<(https?://\S+)>$", d["source"])
        if m and _kind(d["source"]):
            out.append({**d, "url": m.group(1), "kind": _kind(d["source"]),
                        "title": d["source"][len(PREFIXES[_kind(d["source"])]):m.start()].strip()})
    return {"clips": out}


@router.get("/extension.zip")
def extension_zip():
    if not (EXTENSION_DIR / "manifest.json").exists():
        raise HTTPException(404, "Extension folder not found next to the backend")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(EXTENSION_DIR.rglob("*")):
            if p.is_file():
                z.write(p, Path("ai-studio-clipper") / p.relative_to(EXTENSION_DIR))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="ai-studio-clipper.zip"'})
