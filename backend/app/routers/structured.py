from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.providers.llm import list_models
from app.structured import engine, presets
from app.structured.jsonfix import check_schema, check_text

router = APIRouter(prefix="/api/structured", tags=["structured outputs"])


def _model(model: str | None) -> str:
    ids = [m.id for m in list_models()]
    if model and model not in ids:
        raise HTTPException(400, f"Unknown model '{model}'.")
    return model or ids[0]


def _case(kind: str, case_id: str | None) -> dict | None:
    if case_id is None:
        return None
    case = next((c for c in presets.eval_cases()[kind] if c["id"] == case_id), None)
    if case is None:
        raise HTTPException(404, f"Unknown benchmark case '{case_id}'")
    return case


class ValidateReq(BaseModel):
    schema_: dict = Field(alias="schema")
    text: str = Field(max_length=20_000)


class RunReq(BaseModel):
    schema_: dict | None = Field(None, alias="schema")
    input: str | None = Field(None, max_length=8000)
    model: str | None = None
    strategy: Literal["prompt", "retry", "native", "constrained"] = "retry"
    max_retries: int = Field(2, ge=0, le=4)
    case_id: str | None = None


class ToolsReq(BaseModel):
    prompt: str | None = Field(None, max_length=1000)
    model: str | None = None
    strategy: Literal["prompt", "native", "constrained"] = "prompt"
    max_steps: int = Field(4, ge=1, le=6)
    case_id: str | None = None


@router.get("/presets")
def get_presets():
    return {"schemas": presets.SCHEMAS, "tools": presets.TOOLS, "eval": presets.eval_cases(),
            "strategies": engine.STRATEGIES}


@router.post("/validate")
def validate_text(req: ValidateReq):
    """Parse and validate JSON against a schema without any model: shows lenient repairs and error paths."""
    try:
        check_schema(req.schema_)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return check_text(req.text, req.schema_)


@router.post("/run")
def run(req: RunReq):
    case = _case("extraction", req.case_id)
    schema = presets.SCHEMAS[case["schema"]]["schema"] if case else req.schema_
    text = case["input"] if case else req.input
    if not schema or not text:
        raise HTTPException(400, "Send a schema and input text, or a benchmark case_id")
    try:
        res = engine.run_schema(schema, text, _model(req.model), req.strategy, req.max_retries)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if case:
        res["accuracy"] = engine.field_accuracy(res["value"], case["gold"])
    return res


@router.post("/tools")
def tools(req: ToolsReq):
    case = _case("tools", req.case_id)
    prompt = case["prompt"] if case else req.prompt
    if not prompt:
        raise HTTPException(400, "Send a prompt or a benchmark case_id")
    try:
        res = engine.run_tools(prompt, _model(req.model), req.strategy, req.max_steps)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if case:
        res["score"] = engine.score_tools(res, case)
    return res
