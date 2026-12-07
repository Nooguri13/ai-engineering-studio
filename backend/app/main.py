from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core.auth import AuthError, AuthMiddleware, QuotaExceeded
from app.routers import (agents, audio, auth, clipper, evals, finetune, forecast, graph, llm, llmops, ml, optimize, rag,
                         rag_advanced, sql, structured, system, vision, voice)
from app.routers import (agents, audio, auth, clipper, distill, docai, evals, finetune, forecast, graph, llm, llmops, ml, optimize, rag,

app = FastAPI(
    title="AI Engineering Studio",
    description="Full-stack AI platform: RAG, embeddings, vector DBs, multi-model LLMs, speech, ML and cost tracking.",
    version="1.0.0",
)
app.add_middleware(AuthMiddleware)  # added first so CORS wraps it and 401s still carry CORS headers
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-TTS-Model", "X-TTS-Latency-Ms"])

for r in (system, rag, llm, ml, audio, evals, finetune, vision, voice, clipper, rag_advanced, graph, sql, forecast, llmops, optimize, agents, distill, docai, structured, auth):
    app.include_router(r.router)

if (static := get_settings().static_dir) and static.is_dir():
    app.mount("/", StaticFiles(directory=static, html=True), name="web")  # after the API routes so /api/* wins


@app.exception_handler(QuotaExceeded)
async def quota_exceeded(_: Request, e: QuotaExceeded):
    return JSONResponse({"detail": str(e)}, 429)


@app.exception_handler(AuthError)
async def auth_error(_: Request, e: AuthError):
    return JSONResponse({"detail": str(e)}, 401)
