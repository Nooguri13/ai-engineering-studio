from collections import defaultdict

from fastapi import APIRouter
from pydantic import BaseModel

from app.agent import router as agent
from app.config import get_settings
from app.core.costs import AUDIO_PRICING, PRICING, count_tokens, estimate_cost, project_monthly
from app.core.storage import get_store, storage_backend
from app.providers.embeddings import get_embedder
from app.providers.llm import default_model, list_models
from app.rag.vectorstore import get_vector_store

router = APIRouter(prefix="/api", tags=["System, Agent & Costs"])


class EstimateReq(BaseModel):
    text: str = ""
    expected_output_tokens: int = 300
    requests_per_day: int = 1000


class AgentReq(BaseModel):
    query: str
    model: str | None = None


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/system")
def system():
    s = get_settings()
    vs = get_vector_store()
    emb = get_embedder()
    return {
        "default_model": default_model(),
        "models": [m.__dict__ for m in list_models()],
        "embedding": {"model": emb.name, "provider": emb.provider},
        "vector_store": {"backend": vs.name, "chunks": vs.count()},
        "storage": storage_backend(),
        "integrations": {
            "openai": bool(s.openai_api_key),
            "oss_api": bool(s.oss_api_base_url),
            "supabase": bool(s.supabase_url and s.supabase_key),
            "mongodb": bool(s.mongodb_uri),
        },
    }


@router.post("/agent")
def run_agent(req: AgentReq):
    return agent.run(req.query, req.model)


@router.get("/costs/pricing")
def pricing():
    return {"llm": PRICING, "audio": AUDIO_PRICING}


@router.post("/costs/estimate")
def estimate(req: EstimateReq):
    tokens = count_tokens(req.text) if req.text else 500
    rows = []
    for model in PRICING:
        if "embedding" in model:
            continue
        est = estimate_cost(model, tokens, req.expected_output_tokens)
        rows.append({**project_monthly(model, req.requests_per_day, tokens, req.expected_output_tokens),
                     "input_tokens": est.input_tokens})
    rows.append({"model": "local Hugging Face model", "cost_per_request": 0, "daily": 0, "monthly": 0,
                 "yearly": 0, "input_tokens": tokens, "note": "free API, but you pay for compute/hosting"})
    return {"input_tokens": tokens, "output_tokens": req.expected_output_tokens,
            "estimates": sorted(rows, key=lambda r: r["monthly"])}


@router.get("/costs/usage")
def usage():
    events = get_store().find("usage", 5000)
    by_feature: dict = defaultdict(lambda: {"calls": 0, "cost_usd": 0.0, "tokens": 0, "latency_ms": 0.0})
    by_model: dict = defaultdict(lambda: {"calls": 0, "cost_usd": 0.0, "tokens": 0})
    for e in events:
        f, m = by_feature[e["feature"]], by_model[e["model"]]
        tok = e.get("input_tokens", 0) + e.get("output_tokens", 0)
        f["calls"] += 1; f["cost_usd"] += e["cost_usd"]; f["tokens"] += tok; f["latency_ms"] += e["latency_ms"]
        m["calls"] += 1; m["cost_usd"] += e["cost_usd"]; m["tokens"] += tok
    for f in by_feature.values():
        f["avg_latency_ms"] = round(f.pop("latency_ms") / f["calls"], 1)
        f["cost_usd"] = round(f["cost_usd"], 6)
    return {
        "total_calls": len(events),
        "total_cost_usd": round(sum(e["cost_usd"] for e in events), 6),
        "total_tokens": sum(e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in events),
        "by_feature": [{"feature": k, **v} for k, v in by_feature.items()],
        "by_model": [{"model": k, **v} for k, v in by_model.items()],
        "recent": events[:50],
    }
