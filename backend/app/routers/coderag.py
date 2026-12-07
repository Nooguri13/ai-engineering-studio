import contextvars
import json
import queue
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.coderag import ask, index, repo
from app.providers import llm
from app.rag.advanced import needs_llm

router = APIRouter(prefix="/api/coderag", tags=["Code RAG"])
_builds = threading.BoundedSemaphore(2)
_bench = threading.Lock()


class IndexReq(BaseModel):
    url: str = Field(min_length=1, max_length=300)  # GitHub URL, or "studio" for this app's own backend


class SearchReq(BaseModel):
    repo: str
    query: str = Field(min_length=1, max_length=1000)
    mode: str = "hybrid"
    k: int = Field(8, ge=1, le=20)


class AskReq(SearchReq):
    model: str | None = None


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _load(rid: str) -> dict:
    try:
        return index.load(rid)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/index")
def build(req: IndexReq):
    if req.url.strip().lower() == "studio":
        rid, meta = "studio", {"name": "AI Engineering Studio (backend)", "url": "studio", "ref": None}
    else:
        try:
            owner, name, ref = repo.parse_url(req.url)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        rid, meta = index.repo_id(owner, name, ref), {"name": f"{owner}/{name}", "url": f"https://github.com/{owner}/{name}", "ref": ref}
    if not _builds.acquire(blocking=False):
        raise HTTPException(429, "Two repositories are already being indexed; try again shortly")
    events: queue.Queue = queue.Queue()

    def work():
        try:
            if rid == "studio":
                files = repo.studio_files()
            else:
                events.put(("status", {"stage": "download"}))
                files = repo.files_from_zip(repo.download(*repo.parse_url(req.url)))
            events.put(("status", {"stage": "embed", "files": len(files)}))
            idx = index.build(files, progress=lambda d, t: events.put(("progress", {"done": d, "total": t})))
            events.put(("done", index.save(rid, meta, idx)))
        except Exception as e:  # noqa: BLE001
            events.put(("error", {"detail": str(e)}))
        finally:
            _builds.release()
            events.put(None)

    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()

    def gen():
        while (ev := events.get()) is not None:
            yield _sse(*ev)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/repos")
def repos():
    return {"repos": index.list_repos()}


@router.delete("/repos/{rid}")
def remove(rid: str):
    try:
        index.delete(rid)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"deleted": rid}


@router.post("/search")
def search(req: SearchReq):
    try:
        return {"results": index.search(_load(req.repo), req.query, req.mode, req.k)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/ask")
def answer(req: AskReq):
    idx = _load(req.repo)
    if req.model and req.model not in {m.id for m in llm.list_models()}:
        raise HTTPException(400, f"Unknown model {req.model}")
    try:
        hits = index.search(idx, req.query, req.mode, req.k)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    def gen():
        yield _sse("sources", hits)
        usage: dict = {}
        if needs_llm(req.model):
            text = ask.extractive(hits)
            yield _sse("token", text)
        else:
            parts = []
            try:
                for tok in llm.stream_chat(ask.messages(idx["meta"]["name"], req.query, hits), req.model, 0.2, 700,
                                           "code-rag", usage):
                    parts.append(tok)
                    yield _sse("token", tok)
            except Exception as e:  # noqa: BLE001
                yield _sse("error", {"detail": str(e)})
            text = "".join(parts)
        yield _sse("citations", ask.check_citations(text, hits, idx["files"]))
        yield _sse("done", usage)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/file")
def file(repo: str, path: str):
    idx = _load(repo)
    if path not in idx["files"]:
        raise HTTPException(404, "File not in the index")
    return {"path": path, "text": idx["files"][path],
            "chunks": [{k: c[k] for k in ("start", "end", "symbol", "kind")} for c in idx["chunks"] if c["path"] == path]}


@router.get("/symbols")
def symbols(repo: str, name: str):
    try:
        return index.symbols(_load(repo), name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/benchmark")
def benchmark():
    if not _bench.acquire(blocking=False):
        raise HTTPException(429, "A benchmark is already running")
    try:
        return ask.benchmark()
    finally:
        _bench.release()
