import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.auth import quota_slot
from app.core.storage import log_usage
from app.interp import explain, lens
from app.ml import classifier

router = APIRouter(prefix="/api/interp", tags=["Interpretability"])
DEFAULT = "HuggingFaceTB/SmolLM2-135M-Instruct"


class LensReq(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    model: str = DEFAULT
    layer: int = 0


class InductionReq(BaseModel):
    model: str = DEFAULT
    length: int = Field(24, ge=4, le=24)
    seed: int = 0


class ShapReq(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    classifier: str = "builtin"
    labels: list[str] = []
    max_evals: int = Field(300, ge=50, le=1000)


def _run(feature: str, model: str, fn, *args):
    start = time.perf_counter()
    try:
        with quota_slot():
            out = fn(*args)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e
    log_usage(f"interp-{feature}", model, "local", 0, 0, 0.0, (time.perf_counter() - start) * 1000)  # counts toward the daily cap
    return out


def _model(name: str):
    if name not in lens.MODELS:
        raise HTTPException(400, f"Model must be one of: {', '.join(lens.MODELS)}")
    return lens.load(name)


@router.get("/models")
def models():
    return {"models": lens.MODELS, "default": DEFAULT,
            "classifiers": ["builtin", "zero-shot"] + [f"model:{n}" for n in classifier.list_models()]}


@router.post("/attention")
def attention(req: LensReq):
    return _run("attention", req.model, lens.attention, *_model(req.model), req.text, req.layer)


@router.post("/induction")
def induction(req: InductionReq):
    return _run("induction", req.model, lens.induction, *_model(req.model), req.length, req.seed)


@router.post("/logit-lens")
def logit_lens(req: LensReq):
    return _run("logit-lens", req.model, lens.logit_lens, *_model(req.model), req.text)


@router.post("/shap/text")
def shap_text(req: ShapReq):
    return _run("shap", req.classifier, explain.explain_text, req.text, req.classifier, req.labels, req.max_evals)


@router.get("/shap/tabular")
def shap_tabular(row: int | None = None):
    try:
        return explain.explain_tabular(row)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
