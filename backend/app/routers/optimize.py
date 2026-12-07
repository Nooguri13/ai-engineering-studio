import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.optim import bench, quant

router = APIRouter(prefix="/api/optimize", tags=["Model optimization"])
CPUS = os.cpu_count() or 1
_last: dict[str, dict] = {}


class EmbedReq(BaseModel):
    batch: int = Field(32, ge=1, le=128)
    runs: int = Field(5, ge=1, le=20)
    threads: int = Field(min(4, CPUS), ge=1, le=CPUS)


class LLMReq(BaseModel):
    new_tokens: int = Field(32, ge=8, le=64)
    threads: int = Field(min(4, CPUS), ge=1, le=CPUS)


class MemReq(BaseModel):
    params_b: float = Field(8, gt=0, le=2000)
    bits: int = Field(16, ge=2, le=32)
    context: int = Field(8192, ge=1, le=1_000_000)
    layers: int = Field(32, ge=1, le=200)
    kv_heads: int = Field(8, ge=1, le=256)
    head_dim: int = Field(128, ge=1, le=1024)
    batch: int = Field(1, ge=1, le=256)
    kv_bits: int = Field(16, ge=2, le=32)


@router.get("/results")
def results():
    return {"embedding": _last.get("embedding"), "llm": _last.get("llm"), "cpus": CPUS,
            "llm_enabled": get_settings().enable_local_llm, "llm_model": bench.LLM_NAME}


@router.post("/embedding")
def embedding(req: EmbedReq):
    try:
        _last["embedding"] = bench.embedding_benchmark(req.batch, req.runs, req.threads)
    except bench.BenchmarkBusy as e:
        raise HTTPException(409, str(e)) from e
    return _last["embedding"]


@router.post("/llm")
def llm(req: LLMReq):
    if not get_settings().enable_local_llm:
        raise HTTPException(400, "Local LLMs are disabled (ENABLE_LOCAL_LLM=false).")
    try:
        _last["llm"] = bench.llm_benchmark(req.new_tokens, req.threads)
    except bench.BenchmarkBusy as e:
        raise HTTPException(409, str(e)) from e
    return _last["llm"]


@router.post("/memory")
def memory(req: MemReq):
    return {bits: quant.memory_estimate(req.params_b, bits, req.context, req.layers, req.kv_heads, req.head_dim,
                                        req.batch, req.kv_bits) for bits in sorted({32, 16, 8, 4, req.bits}, reverse=True)}
