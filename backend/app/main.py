from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routers import agents, audio, clipper, evals, finetune, forecast, graph, llm, llmops, ml, optimize, rag, rag_advanced, sql, system, vision, voice

app = FastAPI(
    title="AI Engineering Studio",
    description="Full-stack AI platform: RAG, embeddings, vector DBs, multi-model LLMs, speech, ML and cost tracking.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-TTS-Model", "X-TTS-Latency-Ms"])

for r in (system, rag, llm, ml, audio, evals, finetune, vision, voice, clipper, rag_advanced, graph, sql, forecast, llmops, optimize, agents):
    app.include_router(r.router)

if (static := get_settings().static_dir) and static.is_dir():
    app.mount("/", StaticFiles(directory=static, html=True), name="web")  # after the API routes so /api/* wins
