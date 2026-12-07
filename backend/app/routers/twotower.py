import contextvars
import threading

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.ml import twotower as tt

router = APIRouter(prefix="/api/recs/two-tower", tags=["Two-tower recommender"])


class TrainReq(BaseModel):
    dataset: str = "movielens-100k"
    epochs: int = Field(10, ge=1, le=30)
    dim: int = Field(64, ge=8, le=256)


class RecReq(BaseModel):
    dataset: str = "movielens-100k"
    history: list[int] = Field(default_factory=list, max_length=200)
    k: int = Field(10, ge=1, le=50)


def _check(name: str) -> None:
    if name not in tt.DATASETS:
        raise HTTPException(400, f"Unknown dataset {name}")


@router.get("/datasets")
def datasets():
    return {"datasets": [{"id": k, "description": v} for k, v in tt.DATASETS.items()]}


@router.post("/train")
def train(req: TrainReq):
    _check(req.dataset)
    if not tt._running.acquire(blocking=False):
        raise HTTPException(409, "A two-tower model is already training; wait for it to finish")
    threading.Thread(target=contextvars.copy_context().run, args=(tt.run_job, req.dataset, req.epochs, req.dim),
                     daemon=True).start()
    return {"started": True}


@router.get("/status")
def status():
    return tt.status()


@router.post("/stop")
def stop():
    tt.stop()
    return {"stopping": True}


@router.get("/items")
def items(dataset: str = "movielens-100k", q: str = ""):
    _check(dataset)
    return {"items": tt.search_items(dataset, q[:100])}


@router.post("/recommend")
def recommend(req: RecReq):
    _check(req.dataset)
    try:
        return tt.recommend(req.dataset, req.history, req.k)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
