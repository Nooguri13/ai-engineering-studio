"""Retrieval-Augmented Generation pipeline."""
from collections.abc import Iterator

from app.config import get_settings
from app.providers.llm import stream_chat
from app.rag.prompts import RAG_PROMPT
from app.rag.vectorstore import get_vector_store


def retrieve(question: str, k: int | None = None, category: str | None = None) -> list[dict]:
    where = {"category": category} if category else None
    return get_vector_store().search(question, k or get_settings().top_k, where)


def build_messages(question: str, hits: list[dict], history: list[dict] | None = None) -> list[dict]:
    context = "\n\n".join(f"[{i + 1}] (source: {h['metadata']['source']})\n{h['text']}" for i, h in enumerate(hits))
    msgs = RAG_PROMPT.format_messages(context=context or "(no documents found)", question=question)
    out = [{"role": "system", "content": msgs[0].content}]
    for h in (history or [])[-6:]:
        out.append({"role": h["role"], "content": h["content"]})
    out.append({"role": "user", "content": msgs[1].content})
    return out


def answer_stream(question: str, model: str | None = None, history: list[dict] | None = None,
                  k: int | None = None, category: str | None = None, usage: dict | None = None,
                  feature: str = "rag") -> tuple[list[dict], Iterator[str]]:
    hits = retrieve(question, k, category)
    msgs = build_messages(question, hits, history)
    return hits, stream_chat(msgs, model, feature=feature, usage=usage)
