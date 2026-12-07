import json
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.evals import guardrails, rag_eval
from app.rag.pipeline import answer_stream, retrieve
from app.routers.rag import load_samples

router = APIRouter(prefix="/api/eval", tags=["Evaluation & Guardrails"])
EVAL_SET = Path(__file__).resolve().parents[2] / "sample_data" / "eval_set.json"


class GuardReq(BaseModel):
    text: str


class AnswerEvalReq(BaseModel):
    question: str
    answer: str | None = None
    model: str | None = None
    judge_model: str | None = None
    k: int = 4


class BenchmarkReq(BaseModel):
    model: str | None = None
    judge_model: str | None = None
    k: int = Field(4, ge=1, le=10)
    generate: bool = True


@router.post("/guardrails")
def check_guardrails(req: GuardReq):
    return {**guardrails.check_input(req.text), "output": guardrails.check_output(req.text)}


def _evaluate(question: str, answer: str | None, model: str | None, judge_model: str | None, k: int,
              expected_source: str | None = None) -> dict:
    usage: dict = {}
    if answer is None:
        hits, stream = answer_stream(question, model, k=k, usage=usage, feature="eval")
        answer = "".join(stream).strip()
    else:
        hits = retrieve(question, k)
    contexts = [h["text"] for h in hits]
    out = {"question": question, "answer": answer, "sources": hits, "usage": usage or None,
           "metrics": rag_eval.answer_metrics(question, answer, contexts),
           "judge": rag_eval.llm_judge(question, answer, contexts, judge_model) if judge_model else None}
    if expected_source:
        out["retrieval"] = rag_eval.retrieval_metrics(hits, expected_source)
    return out


@router.post("/answer")
def evaluate_answer(req: AnswerEvalReq):
    return _evaluate(req.question, req.answer, req.model, req.judge_model, req.k)


@router.get("/dataset")
def dataset():
    return {"items": json.loads(EVAL_SET.read_text())}


@router.post("/benchmark")
def benchmark(req: BenchmarkReq):
    """Run the golden eval set and stream per-question results, then aggregate metrics."""
    items = json.loads(EVAL_SET.read_text())

    def gen():
        load_samples()
        results = []
        for i, item in enumerate(items):
            try:
                if req.generate:
                    r = _evaluate(item["question"], None, req.model, req.judge_model, req.k, item["expected_source"])
                else:
                    hits = retrieve(item["question"], req.k)
                    r = {"question": item["question"], "sources": hits, "metrics": None, "judge": None,
                         "retrieval": rag_eval.retrieval_metrics(hits, item["expected_source"])}
            except Exception as e:  # noqa: BLE001
                yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
                return
            r["index"] = i
            r["expected_source"] = item["expected_source"]
            results.append(r)
            yield f"event: item\ndata: {json.dumps({k: v for k, v in r.items() if k != 'sources'})}\n\n"
        yield f"event: summary\ndata: {json.dumps(rag_eval.summarize(results))}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
