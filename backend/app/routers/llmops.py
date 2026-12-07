import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.llmops import abtest, cache, prompts, tracing
from app.llmops.service import run_prompt
from app.providers.llm import default_model, list_models

router = APIRouter(prefix="/api/llmops", tags=["LLMOps"])
NAME = r"^[a-z0-9][a-z0-9_-]{0,63}$"


class NewVersion(BaseModel):
    name: str = Field(pattern=NAME)
    template: str = Field(min_length=1, max_length=8000)
    model: str | None = None
    temperature: float = Field(0.2, ge=0, le=2)
    note: str = Field("", max_length=300)


class LabelReq(BaseModel):
    label: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    version: int = Field(ge=1)

    @field_validator("label")
    @classmethod
    def not_version_like(cls, v: str) -> str:
        if re.fullmatch(r"v\d+", v):
            raise ValueError('"v<number>" is reserved for versions')
        return v


class RunReq(BaseModel):
    name: str = Field(pattern=NAME)
    values: dict[str, str] = {}
    version: int | None = Field(None, ge=1)
    label: str | None = None
    model: str | None = None
    use_cache: bool = True
    threshold: float = Field(0.92, ge=0.5, le=1.0)


class ABReq(BaseModel):
    name: str = Field(pattern=NAME)
    version_a: int = Field(ge=1)
    version_b: int = Field(ge=1)
    model: str | None = None


def _check_model(model: str | None) -> None:
    if model and model not in {m.id for m in list_models()}:
        raise HTTPException(400, f"Unknown model '{model}'.")


def _err(e: Exception):
    raise HTTPException(404 if isinstance(e, LookupError) else 400, str(e)) from e


@router.get("/prompts")
def list_prompts():
    return {"prompts": prompts.list_prompts()}


@router.post("/prompts")
def new_version(req: NewVersion):
    _check_model(req.model)
    try:
        return prompts.create_version(req.name, req.template, req.model, req.temperature, req.note)
    except ValueError as e:
        _err(e)


@router.post("/prompts/{name}/labels")
def set_label(name: str, req: LabelReq):
    try:
        prompts.set_label(name, req.label, req.version)
    except LookupError as e:
        _err(e)
    return {"ok": True}


@router.get("/prompts/{name}/diff")
def diff(name: str, a: int, b: int):
    try:
        return {"diff": prompts.diff(name, a, b)}
    except LookupError as e:
        _err(e)


@router.post("/run")
def run(req: RunReq):
    _check_model(req.model)
    try:
        return run_prompt(req.name, req.values, req.version, req.label, req.model, req.use_cache, req.threshold)
    except (LookupError, ValueError) as e:
        _err(e)


@router.get("/traces")
def traces(limit: int = 50):
    return {"traces": tracing.list_traces(min(limit, 200))}


@router.get("/traces/{trace_id}")
def trace(trace_id: str):
    t = tracing.get_trace(trace_id)
    if t is None:
        raise HTTPException(404, "Trace not found")
    return t


@router.get("/cache")
def cache_stats():
    return cache.stats()


@router.delete("/cache")
def cache_clear():
    cache.clear()
    return cache.stats()


@router.get("/dataset")
def dataset():
    return {"items": abtest.load_dataset()}


@router.post("/abtest")
def ab(req: ABReq):
    _check_model(req.model)
    try:
        return abtest.run(req.name, req.version_a, req.version_b, req.model or default_model())
    except (LookupError, ValueError) as e:
        _err(e)


@router.get("/assign")
def assign(user_id: str, experiment: str = "support-answer", split: float = 0.5):
    if not 0 < split < 1:
        raise HTTPException(400, "split must be between 0 and 1")
    return {"user_id": user_id, "arm": abtest.assign(user_id, experiment, split)}
