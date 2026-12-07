from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # LLM providers
    openai_api_key: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Any OpenAI-compatible open-source API (Ollama, Groq, Together, vLLM, LM Studio...)
    oss_api_base_url: str | None = None
    oss_api_key: str | None = None
    oss_chat_model: str = "llama3.1"

    # Local Hugging Face models (run on CPU, no key needed)
    local_chat_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_stt_model: str = "tiny.en"
    local_tts_model: str = "facebook/mms-tts-eng"
    enable_local_llm: bool = True
    embedding_provider: str = "local"  # local | openai

    # Storage
    data_dir: Path = BASE_DIR / "data"
    vector_store: str = "chroma"  # chroma | supabase
    supabase_url: str | None = None
    supabase_key: str | None = None
    mongodb_uri: str | None = None
    mongodb_db: str = "ai_studio"

    # Auth: off = single shared workspace; supabase = sign-in required, data private per user
    auth_mode: str = "off"
    supabase_anon_key: str | None = None  # public key the browser uses to sign in
    supabase_jwt_secret: str | None = None  # only for projects still on the legacy HS256 JWT secret
    auth_daily_model_calls: int = 200

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # Browser agent: demo sites only unless this is on (then any public website; private addresses stay blocked)
    browser_allow_internet: bool = False

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    static_dir: Path | None = None  # built frontend to serve from the API (single-container deploys)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
