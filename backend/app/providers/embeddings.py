"""Embedding providers: local Hugging Face sentence-transformers or OpenAI."""
import threading
from functools import lru_cache

import numpy as np

from app.config import get_settings
from app.core.costs import count_tokens, estimate_cost


class LocalEmbedder:
    provider = "huggingface"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class OpenAIEmbedder:
    provider = "openai"

    def __init__(self, model_name: str, api_key: str):
        from openai import OpenAI

        self.name = model_name
        self.client = OpenAI(api_key=api_key)

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.name, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@lru_cache
def get_embedder():
    s = get_settings()
    if s.embedding_provider == "openai" and s.openai_api_key:
        return OpenAIEmbedder(s.openai_embedding_model, s.openai_api_key)
    return LocalEmbedder(s.local_embedding_model)


def embed_texts(texts: list[str]) -> np.ndarray:
    return get_embedder().embed(texts)


def embedding_cost(texts: list[str]) -> float:
    e = get_embedder()
    if e.provider != "openai":
        return 0.0
    return estimate_cost(e.name, sum(count_tokens(t) for t in texts)).cost_usd


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T
