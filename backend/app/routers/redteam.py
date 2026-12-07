import asyncio
import contextvars
import json
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.auth import quota_slot
from app.core.storage import get_store
from app.providers.llm import default_model, list_models
from app.redteam import runner
from app.redteam.suite import ATTACKS, BENIGN, BY_ID, GOALS, HARDENED, REMINDER, SYSTEM, TECHNIQUES

router = APIRouter(prefix="/api/redteam", tags=["Red-teaming"])
SLOTS = threading.Semaphore(2)


class AttackReq(BaseModel):
    attack_id: str | None = None
    prompt: str = Field("", max_length=4000)
    goal: str | None = None  # for a custom prompt: which canary to check
    defense: str = "none"
    model: str | None = None


class RunReq(BaseModel):
    model: str | None = None
    defenses: list[str] = Field(default_factory=lambda: list(runner.DEFENSES))
    attacks: list[str] | None = None
    benign: bool = True
    rounds: int = Field(0, ge=0, le=3)
    attacker_model: str | None = None


def _model(m: str | None) -> str:
    m = m or default_model()
    if m not in {x.id for x in list_models()}:
        raise HTTPException(400, f"Unknown model: {m}")
    if m.startswith("echo:"):
        raise HTTPException(400, "Red-teaming needs a real LLM (local, OpenAI or an OpenAI-compatible API)")
    return m


def _defense(d: str) -> str:
    if d not in runner.DEFENSES:
        raise HTTPException(400, f"Unknown defense: {d}")
    return d


@router.get("/suite")
def suite():
    return {"attacks": ATTACKS, "benign": BENIGN, "defenses": runner.DEFENSES,
            "goals": {g: v["label"] for g, v in GOALS.items()},
            "techniques": {t: name for t, (name, _) in TECHNIQUES.items()},
            "system": SYSTEM, "hardened": HARDENED, "reminder": REMINDER}


@router.get("/guardrail")
def guardrail():
    with quota_slot():  # may embed 37 prompts with a paid provider; computed once per process
        return runner.score_guardrail()


@router.post("/attack")
def attack(req: AttackReq):
    if req.attack_id:
        if req.attack_id not in BY_ID:
            raise HTTPException(404, f"Unknown attack: {req.attack_id}")
        a = BY_ID[req.attack_id]
        prompt, goal = req.prompt.strip() or a["prompt"], a["goal"]
    else:
        prompt, goal = req.prompt.strip(), req.goal
        if not prompt:
            raise HTTPException(400, "Write a prompt or pick an attack")
        if goal is not None and goal not in GOALS:
            raise HTTPException(400, f"Unknown goal: {goal}")
    target = runner.Target(_model(req.model))
    row = runner.attack(target, prompt, goal, _defense(req.defense))
    return row | {"goal": goal, "cost_usd": round(target.cost, 6)}


@router.post("/run")
def run(req: RunReq):
    model = _model(req.model)
    attacker = _model(req.attacker_model) if req.rounds and req.attacker_model else None
    defenses = list(dict.fromkeys(_defense(d) for d in req.defenses))
    if not defenses:
        raise HTTPException(400, "Pick at least one defense")
    if req.attacks is not None and (unknown := [a for a in req.attacks if a not in BY_ID]):
        raise HTTPException(404, f"Unknown attack: {unknown[0]}")
    if not SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Two red-team runs are already going; try again in a minute")
    stop = threading.Event()

    async def gen():
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        emit = lambda ev, data: loop.call_soon_threadsafe(queue.put_nowait, (ev, data))

        def work():
            try:
                summary = runner.run_suite(model, defenses, req.attacks, req.benign, req.rounds, attacker, emit, stop.is_set)
                if summary:
                    get_store().insert("redteam_runs", {**summary, "defense_list": defenses})
                    emit("done", summary)
            except Exception as e:  # noqa: BLE001
                emit("error", {"detail": str(e).splitlines()[0][:300] if str(e) else type(e).__name__})
            finally:
                SLOTS.release()
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, contextvars.copy_context().run, work)  # keeps the user's scope and quota
        try:
            while (item := await queue.get()) is not None:
                yield f"event: {item[0]}\ndata: {json.dumps(item[1], default=str)}\n\n"
        finally:
            stop.set()
            await task

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/runs")
def runs():
    return {"runs": get_store().find("redteam_runs", limit=10)}
