import asyncio
import contextvars
import json
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.multiagent import mcp
from app.multiagent.graph import GRAPH
from app.multiagent.tools import TOOLS
from app.providers.llm import default_model, list_models

router = APIRouter(tags=["Multi-agent & MCP"])


class RunReq(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    model: str | None = None
    max_revisions: int = Field(1, ge=0, le=3)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/api/agents/run")
async def run(req: RunReq):
    model = req.model or default_model()
    if model not in {m.id for m in list_models()}:
        raise HTTPException(400, f"Unknown model: {model}")
    state = {"question": req.question.strip(), "model": model, "max_revisions": req.max_revisions, "events": [],
             "usage": [], "revisions": 0}

    async def gen():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def work():
            final = dict(state)
            try:
                for update in GRAPH.stream(state, stream_mode="updates"):
                    for node, delta in update.items():
                        final.update(delta)
                        loop.call_soon_threadsafe(queue.put_nowait, ("step", {"node": node, "event": delta["events"][-1]}))
                total = sum(u.get("cost_usd", 0) for u in final["usage"])
                loop.call_soon_threadsafe(queue.put_nowait, ("done", {
                    "answer": final["draft"], "critique": final["critique"], "revisions": final["revisions"],
                    "calls": len(final["usage"]), "cost_usd": round(total, 6), "model": model}))
            except Exception as e:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": str(e)}))
            loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, contextvars.copy_context().run, work)  # keeps the user's data scope and quota
        while (item := await queue.get()) is not None:
            yield _sse(*item)
        await task

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/api/agents/graph")
def graph():
    return {"nodes": ["planner", "researcher", "writer", "critic"],
            "edges": [["planner", "researcher"], ["researcher", "writer"], ["writer", "critic"],
                      ["critic", "writer", "revise"], ["critic", "END", "approved"]],
            "mermaid": GRAPH.get_graph().draw_mermaid(), "tools": list(TOOLS)}


def _origin_ok(request: Request) -> bool:
    """MCP Streamable HTTP servers must validate Origin to stop DNS-rebinding attacks from web pages."""
    origin = request.headers.get("origin")
    if not origin:
        return True  # non-browser clients (Claude Desktop, Cursor, curl) send no Origin
    # Never trust the Host header here: after DNS rebinding it matches the attacker's origin.
    return origin in get_settings().cors_origins or urlparse(origin).hostname in ("localhost", "127.0.0.1", "::1")


@router.post("/api/mcp")
async def mcp_endpoint(request: Request):
    if not _origin_ok(request):
        raise HTTPException(403, "Origin not allowed")
    try:
        msg = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": mcp.PARSE_ERROR, "message": "Parse error"}},
                            status_code=400)
    if isinstance(msg, list):
        return JSONResponse(mcp.handle(None) | {"error": {"code": mcp.INVALID_REQUEST,
                                                          "message": "JSON-RPC batching is not supported"}},
                            status_code=400)
    res = await asyncio.to_thread(mcp.handle, msg)
    if res is None:
        return Response(status_code=202)
    headers = {"MCP-Protocol-Version": res["result"]["protocolVersion"]} if msg.get("method") == "initialize" \
        and "result" in res else {}
    return JSONResponse(res, headers=headers)


@router.get("/api/mcp")
def mcp_get():
    raise HTTPException(405, "This server does not offer a server-initiated SSE stream")
