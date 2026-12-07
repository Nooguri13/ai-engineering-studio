# AI Engineering Studio

A full-stack AI engineering platform for learning and showing modern AI skills: RAG, embeddings, vector databases, OpenAI and open-source LLMs, Hugging Face, LangChain, prompt engineering, speech-to-text, text-to-speech, audio processing, classification, recommendations, anomaly detection, and cost tracking.

**It needs no API keys.** By default everything runs on free, local Hugging Face models. Add an OpenAI key, an OpenAI-compatible open-source API (Ollama, Groq, Together, vLLM), Supabase, or MongoDB when you want them.

## Modules

| Page | What it does | Concepts |
| --- | --- | --- |
| Dashboard | Calls, tokens, spend and latency for every AI call | Observability, cost tracking |
| RAG Knowledge Base | Upload PDF/TXT/MD, chat with documents, see cited source chunks | Chunking (LangChain), embeddings, vector DB, retrieval, streaming (SSE), prompt templates |
| Advanced RAG | Hybrid BM25 + vector search, Reciprocal Rank Fusion, cross-encoder reranking, MMR, query rewriting, multi-query and HyDE, with a per-step trace and a retriever benchmark | Sparse vs. dense retrieval, rank fusion, reranking, hit rate / MRR |
| GraphRAG | Builds a knowledge graph from your documents (rule-based or LLM triple extraction), answers multi-hop questions by walking relations, and benchmarks against vector RAG | Knowledge graphs, entity linking, multi-hop reasoning, personalized PageRank, Louvain communities, global vs. local search |
| Code RAG | Indexes a GitHub repository (or this Studio's backend), chunks code by functions, classes and methods, searches with code-aware BM25 + embeddings, answers with checked `[path:lines]` citations, finds symbol definitions and references, and benchmarks chunking and retrievers | AST chunking, identifier tokenization, hybrid retrieval, citation grounding, hit@k / MRR |
| Embedding Explorer | 2-D PCA map of every chunk, with your query plotted among them | Embeddings, cosine similarity, dimensionality reduction |
| Voice Assistant | Record or upload audio, then transcribe, answer with RAG, and speak the answer | Speech-to-text (Whisper), text-to-speech (MMS-TTS / OpenAI TTS), audio analysis (RMS, silence, waveform) |
| Multimodal | Search images by text or by image, caption them, classify against any labels, and generate images from text | CLIP embeddings, image vector search, BLIP captioning, zero-shot image classification, diffusion (BK-SDM-Tiny / gpt-image-1-mini) |
| Realtime Voice Agent | Talk to the agent over a WebSocket and interrupt it mid-sentence | Streaming PCM audio, voice activity detection, turn-taking, streaming LLM tokens, sentence-level TTS, barge-in, latency metrics |
| Browser Extension | Chrome extension that saves, summarizes or answers questions about the page you are reading | Manifest V3, content extraction, map-reduce summarization, PII redaction, ingestion into the vector DB |
| AI Agent | Routes a request to the right tool and shows the trace | Semantic routing, tool use, agents |
| Text-to-SQL | Answers English questions over a sample e-commerce SQLite database, charts the result, and benchmarks execution accuracy | Schema grounding, few-shot SQL, self-correction from errors, SQL sandboxing, semantic layer |
| Model Arena | Same prompt to several models in parallel; compare answer, latency, tokens, cost | Multi-model, OpenAI vs. open source |
| Prompt Lab | Zero-shot, few-shot, chain-of-thought, role, and structured-JSON prompts | Prompt engineering |
| Cost Calculator | Per-request, daily, monthly, and yearly cost across GPT, Claude, Gemini, Llama | Token counting (tiktoken), pricing |
| Evals & Guardrails | PII redaction, prompt-injection blocking, sentence-level hallucination check, LLM-as-judge, golden-set benchmark | LLM evaluation, hit rate / MRR, responsible AI |
| Interpretability | Attention maps for every layer and head with head-role scores (previous-token, attention sink, entropy) and an induction-head finder; logit lens across all layers; SHAP Shapley-value explanations for the text classifiers (with a deletion faithfulness check) and TreeSHAP for the Isolation Forest anomaly detector | Attention heads, induction heads, logit lens, residual stream, SHAP, explanation faithfulness |
| Red-teaming | 27 jailbreaks (3 goals × 9 techniques: role-play, fake authority, encoding, payload splitting, fake conversation, other language, indirect injection…) against 5 defenses; canary-graded attack success rates, input-guardrail precision/recall, over-refusal on harmless prompts, optional PAIR-style adaptive attacker | Jailbreaks, prompt injection, attack success rate, defense in depth, guardrail evaluation, automated red-teaming |
| Fine-tuning Lab | LoRA-train SmolLM2-135M or Qwen 0.5B on CPU; loss curve, before/after accuracy, base vs fine-tuned comparison | Fine-tuning, LoRA / PEFT, hyperparameters, training cost |
| Distillation | A teacher LLM writes labelled support tickets; length, duplicate, test-leak and label-agreement filters; a 135M student is LoRA-trained on them and scored next to the teacher on 48 real tickets | Knowledge distillation, synthetic data, decontamination, teacher/student |
| Preference Tuning | Align SmolLM2-135M with DPO, IPO or hinge loss on chosen/rejected answer pairs; reward margin, before/after answers on held-out prompts | RLHF, DPO, reference model / KL, preference data |
| LLMOps | Versioned prompts with production/staging labels and diffs, traced LLM calls with a span waterfall, exact + semantic cache, offline A/B tests with bootstrap confidence intervals | Observability, prompt management, caching, experimentation |
| Classification | Zero-shot labels, or train your own classifier on embeddings and get metrics | Pre-trained models, training, transfer learning |
| Recommendations | Likes and dislikes feed a hybrid recommender, plus semantic search | Content-based + popularity hybrid, cold start |
| Two-tower Recommender | Trains a user-tower / item-tower model on MovieLens 100K (or synthetic data) and compares it with popularity, the classical content + popularity recommender and item-kNN on the same leave-last-out split; pick items you like to compare the four lists | Two-tower retrieval, in-batch sampled softmax, logQ correction, Recall@10 / NDCG@10, coverage |
| Anomaly Detection | Isolation Forest on any CSV, with per-feature explanations; semantic text outliers | Unsupervised learning, fraud detection |
| Forecasting | Forecast a daily metric (sample or CSV) with naive, seasonal-naive, Holt-Winters and Fourier-regression models; rolling-origin backtest; anomaly alerts and CUSUM level shifts | Seasonality, prediction intervals, backtesting, MAE/sMAPE/MASE, robust z-score, change-point detection |
| Model Optimization | Benchmarks fp32, int8 dynamic, simulated 4-bit, ONNX Runtime fp32/int8 on a real encoder and a small LLM; serving memory planner | Quantization, ONNX export, speed vs accuracy, perplexity, KV cache |
| Document AI | Parses digital PDFs, scanned PDFs and images into titles, headings, paragraphs, lists, captions, tables and "Label: value" fields with page previews and layout boxes; CPU OCR with RapidOCR; benchmark against plain text extraction; section-aware chunks into the knowledge base | Layout analysis, reading order, OCR, table extraction, key-value extraction, document chunking |
| Multi-agent + MCP | LangGraph planner, researcher, writer and critic with a revision loop; the Studio's tools served over MCP (Streamable HTTP at `/api/mcp` and stdio) | Multi-agent orchestration, reflection, Model Context Protocol |
| Browser Agent | Playwright drives headless Chromium: the LLM reads numbered page elements and returns one JSON action per step (click, type, select, goto, back, done); 8 graded tasks on offline demo sites | Web agents, observe-act loops, element grounding, agent evaluation, URL allowlisting |
| Structured Outputs | JSON-schema playground (editable schema, lenient parsing, validation errors by path), retry-with-errors loop, native strict mode / JSON mode, constrained decoding on the local model, typed function calling with a tool trace, and a benchmark across strategies | JSON Schema, structured generation, tool calling, argument validation, field accuracy |

## Architecture

```
React + TypeScript + Tailwind (Vite)  ──/api──▶  FastAPI (Python)
                                                  ├─ LLM gateway: OpenAI │ OpenAI-compatible OSS API │ local Hugging Face (Qwen2.5) │ extractive fallback
                                                  ├─ Embeddings: sentence-transformers (all-MiniLM-L6-v2) │ OpenAI text-embedding-3-small
                                                  ├─ Vector DB: ChromaDB (local) │ Supabase Postgres + pgvector
                                                  ├─ Audio: faster-whisper │ OpenAI Whisper, MMS-TTS │ OpenAI TTS, PyAV
                                                  ├─ ML: scikit-learn (logistic regression, Isolation Forest), hybrid recommender
                                                  └─ Storage: SQLite │ MongoDB (usage logs, interactions)
```

Code layout:

- `backend/app/providers`: LLM and embedding providers, with usage and cost logging
- `backend/app/rag`: ingestion, chunking, vector stores, prompts, RAG pipeline
- `backend/app/ml`: classifier, recommender, anomaly detection
- `backend/app/audio`: audio decoding and analysis, STT, TTS
- `backend/app/agent`: semantic tool router
- `backend/app/core`: pricing table, token counting, storage
- `frontend/src/pages`: one page per module

## Quick start

Requirements: Python 3.12, Node 20+.

```bash
# Backend (http://localhost:8000, API docs at /docs)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional
uvicorn app.main:app --reload

# Frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

The first request that needs a model downloads it from Hugging Face (about 1.5 GB in total). Open the RAG page and click **Load sample AI docs** to get started.

With Docker:

```bash
docker compose up --build     # app at http://localhost:8080
```

### Deploy a public demo (Hugging Face Spaces)

The root `Dockerfile` builds one container that serves the API and the React app on port 7860, with the default local models baked in. A free CPU Space (2 vCPU, 16 GB RAM) runs it with no API keys.

```bash
pip install huggingface-hub
HF_TOKEN=hf_xxx python scripts/deploy_space.py <your-hf-user>/ai-engineering-studio
```

To redeploy on every push to `main`, add an `HF_TOKEN` repository secret and an `HF_SPACE` repository variable (`<user>/<space>`); `.github/workflows/deploy-space.yml` then runs automatically. A public Space has no login, so all visitors share (and can delete) the same uploaded data, and you should only add an `OPENAI_API_KEY` Space secret if you accept that visitors can spend it. Uploaded data is wiped when the Space restarts.

## Configuration

All settings live in `backend/.env` (see `backend/.env.example`).

| Feature | Setting |
| --- | --- |
| OpenAI chat, embeddings, Whisper, TTS | `OPENAI_API_KEY`, `EMBEDDING_PROVIDER=openai` |
| Open-source API (Ollama, Groq, Together, vLLM) | `OSS_API_BASE_URL`, `OSS_API_KEY`, `OSS_CHAT_MODEL` |
| Local models | `LOCAL_CHAT_MODEL`, `LOCAL_EMBEDDING_MODEL`, `LOCAL_STT_MODEL`, `LOCAL_TTS_MODEL`, `ENABLE_LOCAL_LLM` |
| Supabase pgvector | Run `supabase/schema.sql`, then set `VECTOR_STORE=supabase`, `SUPABASE_URL`, `SUPABASE_KEY` (service-role key; the table has row-level security on) |
| MongoDB | `MONGODB_URI`, `MONGODB_DB` |
| Supabase Auth (user accounts) | `AUTH_MODE=supabase`, `SUPABASE_URL`, `SUPABASE_ANON_KEY` (public key the browser signs in with), `AUTH_DAILY_MODEL_CALLS` (per-user daily cap, default 200). Only projects still on the legacy JWT secret need `SUPABASE_JWT_SECRET`. |
| Browser agent on the open web | `BROWSER_ALLOW_INTERNET=true` lets the agent open public websites; private and loopback addresses stay blocked. Off by default, so only the offline demo sites work. |

With `AUTH_MODE=supabase`, every `/api` call needs a Supabase access token. Each user then has a private knowledge base (including web clips and the Advanced RAG keyword index), knowledge graph, image gallery, LoRA adapters and training jobs, LLMOps prompts, traces and cache, usage log, recommendation history and set of classifiers. Files go in `data/users/<user id>/`. The sample shop database, the forecasting samples and Model Optimization benchmark results are shared read-only demo data. The Chrome extension and MCP HTTP clients send the access token as a Bearer header (copy it from the Browser Extension page); the stdio MCP server uses the shared workspace. Sign-in supports email and password, magic links and GitHub. In the Supabase dashboard, enable the GitHub provider and add your site URL under Auth → URL Configuration. The backend verifies tokens itself, using the project's JWKS keys (or the legacy HS256 secret), so it doesn't call Supabase on each request.

Changing the embedding model changes the vector dimension. Re-ingest documents after switching, and update `vector(384)` in `supabase/schema.sql` (OpenAI `text-embedding-3-small` is 1536).

## Cost notes

- Local models cost $0 but are slower on CPU (a RAG answer from Qwen2.5-0.5B takes about 30 s).
- `gpt-4o-mini` is about 16x cheaper than `gpt-4o` per token. Use the Cost Calculator to compare models at your traffic.
- Retrieval keeps prompts short: only the top-k chunks are sent, not whole documents.
- Every call is logged with tokens, cost and latency, and shows up on the Dashboard.

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && pytest -q
cd frontend && npm run lint && npm run build
```

Backend tests cover every module: RAG, advanced retrieval, GraphRAG, Text-to-SQL, forecasting, LLMOps, model optimization, multi-agent + MCP, auth, classification, recommendations, anomaly detection, the agent, prompts and costs. They use local embeddings and the extractive fallback model, so they need no keys and no LLM download.

## Learning path

1. **Embeddings and vector search**: Embedding Explorer, then the RAG search endpoint.
2. **RAG**: read `backend/app/rag/pipeline.py`, then try different chunk sizes in `.env`. Then open Advanced RAG and run the benchmark to see why hybrid search beats vector or keyword search alone (`backend/app/rag/advanced.py`).
3. **GraphRAG**: load the Nimbus Labs samples on the GraphRAG page and run the benchmark to see where vector search fails on multi-hop questions (`backend/app/graph/kg.py`).
4. **Prompt engineering**: compare strategies in Prompt Lab.
5. **Model selection and cost**: Model Arena and Cost Calculator.
6. **Classical ML on embeddings**: Classification, Recommendations, Anomaly Detection. Then Forecasting: compare models with a backtest before trusting one, and alert on residuals rather than raw values.
7. **Speech**: Voice Assistant (STT, RAG, TTS pipeline), then Realtime Voice Agent and `backend/app/audio/realtime.py` (VAD, streaming, barge-in).
8. **Multimodal**: CLIP image search and zero-shot labels, captioning, and text-to-image in `backend/app/multimodal/vision.py`.
9. **Text-to-SQL**: ask questions on the Text-to-SQL page, then read the sandbox in `backend/app/sql/db.py` and run the benchmark with different models.
10. **Agents**: AI Agent, then add your own tool in `backend/app/agent/router.py`. Next, Multi-agent + MCP: add a tool to `backend/app/multiagent/tools.py` and it appears in the agents and to MCP clients. Then Browser Agent: run a task and follow each step's screenshot, or add a task with a checker in `backend/app/browser/tasks.py`.
11. **Browser**: Browser Extension page, then `extension/` (MV3 popup, service worker, `chrome.scripting`) and `backend/app/routers/clipper.py` (map-reduce summaries).
12. **Fine-tuning**: train a LoRA adapter in Fine-tuning Lab and compare base vs fine-tuned answers. Then let a bigger model write the training data in Distillation. Then align the model with preferences instead of target answers in Preference Tuning.
13. **LLMOps**: on the LLMOps page, save a prompt version, run it twice to see a cache hit, then A/B test v1 vs v2.
14. **Model optimization**: run the Model Optimization benchmarks, then read `backend/app/optim/quant.py` to see how int8 and 4-bit quantization work.
15. **Document AI**: on the Document AI page, open `northwind_q3_report.pdf` and compare Plain text vs layout: plain extraction interleaves the two columns. Open the scanned copy to see OCR, then run the parser benchmark. The parser is `backend/app/docai/layout.py`; the samples are generated by `backend/scripts/make_docai_samples.py`.
16. **Structured outputs**: on the Structured Outputs page, run the invoice preset with `prompt`, `retry` and `constrained`, then read `backend/app/structured/constrained.py` to see how a decoder that only offers schema-legal tokens makes even a 0.5B model's JSON always valid.
17. **Production**: swap Chroma for Supabase, SQLite for MongoDB, local models for APIs, and turn on `AUTH_MODE=supabase`.
