import json
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.providers.llm import stream_chat
from app.rag import advanced
from app.rag.pipeline import build_messages
from app.routers.rag import load_samples

router = APIRouter(prefix="/api/rag/advanced", tags=["Advanced RAG"])
EVAL_SET = Path(__file__).resolve().parents[2] / "sample_data" / "retrieval_eval.json"


class AdvancedSearchReq(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field("hybrid", pattern="^(vector|bm25|hybrid)$")
    k: int = Field(4, ge=1, le=20)
    candidates: int = Field(20, ge=1, le=100)
    rerank: bool = False
    rewrite: bool = False
    multi_query: bool = False
    hyde: bool = False
    mmr: bool = False
    category: str | None = None
    model: str | None = None

    def run(self) -> dict:
        return advanced.search(self.query, mode=self.mode, k=self.k, candidates=max(self.candidates, self.k),
                               rerank_results=self.rerank, rewrite=self.rewrite, multi_query=self.multi_query,
                               hyde=self.hyde, use_mmr=self.mmr, category=self.category, model=self.model)


class AdvancedChatReq(AdvancedSearchReq):
    history: list[dict] = []


class BenchmarkReq(BaseModel):
    k: int = Field(1, ge=1, le=10)
    presets: list[str] = Field(list(advanced.PRESETS), max_length=len(advanced.PRESETS))


@router.post("/search")
def search(req: AdvancedSearchReq):
    return req.run()


@router.post("/chat")
def chat(req: AdvancedChatReq):
    def gen():
        usage: dict = {}
        try:
            res = req.run()
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
            return
        yield f"event: trace\ndata: {json.dumps({k: v for k, v in res.items() if k != 'results'})}\n\n"
        yield f"event: sources\ndata: {json.dumps(res['results'])}\n\n"
        try:
            for tok in stream_chat(build_messages(req.query, res["results"], req.history), req.model,
                                   feature="rag-advanced", usage=usage):
                yield f"event: token\ndata: {json.dumps(tok)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
        yield f"event: done\ndata: {json.dumps(usage)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/benchmark")
def benchmark(req: BenchmarkReq):
    """Chunk-level hit rate, MRR and latency of each retrieval preset. A hit is a chunk containing the expected phrase."""
    load_samples()
    items = json.loads(EVAL_SET.read_text())
    rows = []
    for name in dict.fromkeys(req.presets):
        if name not in advanced.PRESETS:
            continue
        ranks, latency = [], []
        for item in items:
            res = advanced.search(item["question"], k=req.k, **advanced.PRESETS[name])
            latency.append(res["total_ms"])
            texts = [h["text"].lower() for h in res["results"]]
            ranks.append(next((i + 1 for i, t in enumerate(texts) if item["expected_phrase"].lower() in t), None))
        rows.append({"preset": name, "hit_rate": round(sum(r is not None for r in ranks) / len(ranks), 4),
                     "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 4),
                     "avg_ms": round(sum(latency) / len(latency), 1), "per_question": ranks})
    return {"k": req.k, "questions": [i["question"] for i in items], "rows": rows}
