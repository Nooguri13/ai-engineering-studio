"""RAG evaluation: retrieval metrics, embedding-based grounding (hallucination check) and LLM-as-judge."""
import json
import re

import numpy as np

from app.providers.embeddings import embed_texts
from app.providers.llm import chat

GROUNDING_THRESHOLD = 0.6

JUDGE_PROMPT = """You are grading an AI assistant's answer. Use only the context to judge it.

Context:
{context}

Question: {question}
Answer: {answer}

Score each criterion from 1 (bad) to 5 (excellent):
- faithfulness: every claim in the answer is supported by the context
- relevance: the answer addresses the question
- completeness: the answer covers what the context says about the question

Reply with only JSON: {{"faithfulness": n, "relevance": n, "completeness": n, "reason": "one sentence"}}"""


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\[\d+\]", "", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*#\t") for p in parts if len(p.split()) >= 3]


def grounding(answer: str, contexts: list[str], threshold: float = GROUNDING_THRESHOLD) -> dict:
    """Mark each answer sentence supported if it is close to some context sentence (hallucination check)."""
    sentences = split_sentences(answer)
    ctx_sentences = [s for c in contexts for s in split_sentences(c)]
    if not sentences or not ctx_sentences:
        return {"faithfulness": 0.0, "sentences": [{"text": s, "score": 0.0, "supported": False} for s in sentences]}
    vecs = embed_texts(sentences + ctx_sentences)
    sims = vecs[: len(sentences)] @ vecs[len(sentences):].T
    best = sims.max(axis=1)
    out = [{"text": s, "score": round(float(b), 4), "supported": bool(b >= threshold),
            "evidence": ctx_sentences[int(i)]} for s, b, i in zip(sentences, best, sims.argmax(axis=1))]
    return {"faithfulness": round(sum(o["supported"] for o in out) / len(out), 4), "sentences": out}


def answer_metrics(question: str, answer: str, contexts: list[str]) -> dict:
    vecs = embed_texts([question, answer or " "] + contexts)
    q, a, ctx = vecs[0], vecs[1], vecs[2:]
    g = grounding(answer, contexts)
    return {
        "faithfulness": g["faithfulness"],
        "answer_relevance": round(float(a @ q), 4),
        "context_relevance": round(float((ctx @ q).mean()), 4) if len(contexts) else 0.0,
        "sentences": g["sentences"],
    }


def retrieval_metrics(hits: list[dict], expected_source: str) -> dict:
    sources = [h["metadata"]["source"] for h in hits]
    rank = sources.index(expected_source) + 1 if expected_source in sources else None
    return {"hit": rank is not None, "rank": rank, "reciprocal_rank": round(1 / rank, 4) if rank else 0.0,
            "retrieved": sources}


def _parse_judge(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    scores = {}
    for key in ("faithfulness", "relevance", "completeness"):
        try:
            scores[key] = min(max(int(data[key]), 1), 5)
        except (KeyError, TypeError, ValueError):
            return None
    return {**scores, "reason": str(data.get("reason", ""))}


def llm_judge(question: str, answer: str, contexts: list[str], model: str) -> dict:
    """LLM-as-judge: ask a (preferably stronger) model to grade the answer against the context."""
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = JUDGE_PROMPT.format(context=context, question=question, answer=answer)
    res = chat([{"role": "user", "content": prompt}], model, temperature=0, max_tokens=200, feature="llm-judge")
    parsed = _parse_judge(res.text)
    return {"scores": parsed, "raw": res.text, "usage": {k: v for k, v in res.dict().items() if k != "text"},
            "error": None if parsed else "Judge did not return valid JSON scores"}


def summarize(results: list[dict]) -> dict:
    def mean(key, sub=None):
        vals = [(r[sub] if sub else r).get(key) for r in results if (r[sub] if sub else r) is not None]
        vals = [float(v) for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "questions": len(results),
        "hit_rate": mean("hit", "retrieval"),
        "mrr": mean("reciprocal_rank", "retrieval"),
        "faithfulness": mean("faithfulness", "metrics"),
        "answer_relevance": mean("answer_relevance", "metrics"),
        "context_relevance": mean("context_relevance", "metrics"),
    }
