import asyncio
import contextvars
import json
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.browser import agent
from app.browser.sites import SITES
from app.browser.tasks import BY_ID, TASKS, public
from app.config import get_settings
from app.core.storage import get_store
from app.providers.llm import default_model, list_models

router = APIRouter(prefix="/api/browser", tags=["Browser agent"])


class RunReq(BaseModel):
    preset: str | None = None  # a benchmark task id: uses its task, start page, starting cart and checker
    task: str = Field("", max_length=1000)
    start_url: str = Field("https://shop.demo/", max_length=500)
    model: str | None = None
    max_steps: int = Field(10, ge=1, le=25)


class BenchReq(BaseModel):
    model: str | None = None
    max_steps: int = Field(12, ge=1, le=25)
    tasks: list[str] | None = None


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _model(m: str | None) -> str:
    m = m or default_model()
    if m not in {x.id for x in list_models()}:
        raise HTTPException(400, f"Unknown model: {m}")
    if m.startswith("echo:"):
        raise HTTPException(400, "The browser agent needs a real LLM (local, OpenAI or an OpenAI-compatible API)")
    return m


def _stream(work):
    """Run work(emit, stopped) in a thread holding a browser slot; stream what it emits as SSE."""
    if not agent.SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Two browser sessions are already running; try again in a minute")
    stop = threading.Event()

    async def gen():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        emit = lambda ev, data: loop.call_soon_threadsafe(queue.put_nowait, (ev, data))

        def run():
            try:
                work(emit, stop.is_set)
            except Exception as e:  # noqa: BLE001
                emit("error", {"detail": str(e).splitlines()[0][:300]})
            finally:
                agent.SLOTS.release()
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, contextvars.copy_context().run, run)  # keeps the user's scope and quota
        try:
            while (item := await queue.get()) is not None:
                yield _sse(*item)
        finally:
            stop.set()  # client went away: the agent stops before its next LLM call
            await task

    return StreamingResponse(gen(), media_type="text/event-stream")


def _grade(t: dict | None, res: dict) -> dict:
    if not t or res["status"] == "cancelled":
        return {}
    ok, detail = t["check"](res["state"], res["answer"])
    return {"success": bool(ok), "check": detail}


@router.get("/info")
def info():
    return {"tasks": [public(t) for t in TASKS], "sites": [f"https://{h}/" for h in SITES],
            "allow_internet": get_settings().browser_allow_internet}


@router.post("/run")
def run(req: RunReq):
    t = None
    if req.preset:
        if req.preset not in BY_ID:
            raise HTTPException(404, f"Unknown task: {req.preset}")
        t = BY_ID[req.preset]
        task, start = t["task"], t["start"]
    else:
        task, start = req.task.strip(), req.start_url.strip()
        if not task:
            raise HTTPException(400, "Describe the task")
    try:
        agent.check_url(start)
    except agent.Blocked as e:
        raise HTTPException(400, str(e)) from e
    model = _model(req.model)

    def work(emit, stopped):
        res = agent.run_task(task, start, model, req.max_steps, cart=t and t.get("cart"), on_step=lambda s: emit("step", s),
                             should_stop=stopped)
        out = {k: res[k] for k in ("answer", "status", "final_url", "final_screenshot", "seconds", "usage")}
        out |= {"steps": len(res["steps"]), "model": model, "preset": req.preset, **_grade(t, res)}
        get_store().insert("browser_runs", {"task": task, "start_url": start, "model": model,
                                            **{k: v for k, v in out.items() if k != "final_screenshot"}})
        emit("done", out)

    return _stream(work)


@router.post("/benchmark")
def benchmark(req: BenchReq):
    ids = list(dict.fromkeys(req.tasks or [t["id"] for t in TASKS]))
    if unknown := [i for i in ids if i not in BY_ID]:
        raise HTTPException(404, f"Unknown task: {unknown[0]}")
    model = _model(req.model)

    def work(emit, stopped):
        rows = []
        for i in ids:
            if stopped():
                return
            t = BY_ID[i]
            res = agent.run_task(t["task"], t["start"], model, req.max_steps, cart=t.get("cart"), should_stop=stopped,
                                 screenshots=False)
            row = {"id": i, "status": res["status"], "steps": len(res["steps"]), "optimal_steps": t["steps"],
                   "seconds": res["seconds"], "answer": res["answer"], "calls": res["usage"]["calls"],
                   "cost_usd": res["usage"]["cost_usd"], "trace": [s.get("summary") or s.get("error") for s in res["steps"]],
                   **_grade(t, res)}
            rows.append(row)
            emit("task", row)
        n = len(rows)
        summary = {"model": model, "tasks": n, "success_rate": round(sum(r.get("success", False) for r in rows) / n, 3),
                   "avg_steps": round(sum(r["steps"] for r in rows) / n, 1),
                   "avg_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
                   "cost_usd": round(sum(r["cost_usd"] for r in rows), 6)}
        get_store().insert("browser_benchmarks", summary)
        emit("done", summary)

    return _stream(work)


@router.get("/runs")
def runs():
    return {"runs": get_store().find("browser_runs", limit=20), "benchmarks": get_store().find("browser_benchmarks", limit=10)}
