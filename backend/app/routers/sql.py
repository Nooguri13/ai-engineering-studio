import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.providers.llm import list_models
from app.sql import agent, db

router = APIRouter(prefix="/api/sql", tags=["text-to-sql"])
EVAL = Path(__file__).resolve().parents[2] / "sample_data" / "sql_eval.json"
EXAMPLES = [
    "Total revenue by month",
    "Top 5 products by revenue in 2025",
    "Revenue by category",
    "How many orders per country?",
    "Average order value by customer segment",
    "Units sold by category for Germany",
    "Which customers have never placed an order?",
    "What share of orders were refunded each month?",
]


def _check_model(model: str | None) -> None:
    if model and model not in {m.id for m in list_models()}:
        raise HTTPException(400, f"Unknown model '{model}'.")


class AskReq(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    model: str | None = None


class RunReq(BaseModel):
    sql: str = Field(min_length=1, max_length=5000)


class BenchReq(BaseModel):
    model: str | None = None


@router.get("/schema")
def schema():
    return {"tables": db.schema(), "prompt": db.schema_prompt(), "examples": EXAMPLES}


@router.post("/ask")
def ask(req: AskReq):
    _check_model(req.model)
    try:
        return agent.ask(req.question, req.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/run")
def run(req: RunReq):
    """Run hand-edited SQL in the same read-only sandbox the agent uses."""
    try:
        res = db.run_sql(req.sql)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {**res, "sql": req.sql, "chart": agent.chart_spec(res["columns"], res["rows"])}


@router.post("/benchmark")
def benchmark(req: BenchReq):
    """Execution accuracy: run generated and gold SQL, compare result sets."""
    _check_model(req.model)
    rows = []
    for item in json.loads(EVAL.read_text()):
        gold = db.run_sql(item["sql"])
        try:
            pred = agent.ask(item["question"], req.model, summary=False)
            ok, sql, error = agent.same_result(pred, gold), pred["sql"], None
        except ValueError as e:
            ok, sql, error = False, None, str(e)
        rows.append({"question": item["question"], "difficulty": item["difficulty"], "correct": ok,
                     "sql": sql, "gold_sql": item["sql"], "error": error})
    return {"model": req.model or "echo:extractive", "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            "rows": rows}
