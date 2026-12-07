"""Advanced retrieval: BM25 keyword search, hybrid fusion (RRF), cross-encoder reranking,
query rewriting, multi-query expansion, HyDE and MMR diversification."""
import math
import re
import threading
import time
from collections import Counter

import numpy as np

from app.config import get_settings
from app.core.auth import user_scope
from app.providers.embeddings import embed_texts
from app.providers.llm import chat, default_model
from app.rag.vectorstore import get_vector_store

STOPWORDS = set(
    "a an and are as at be by can do does for from how in is it its of on or that the this to was what when "
    "where which who why will with you your".split()
)
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[^\W_]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25: term frequency saturated by k1, length-normalized by b, weighted by inverse document frequency."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        if not self.avg:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lens / self.avg)
        for t in set(query):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.tfs], dtype=np.float32)
            out += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return out


_index_lock = threading.Lock()
_indexes: dict[str | None, dict] = {}  # per user, so users don't evict each other's index


def _keyword_index() -> tuple[list[dict], BM25]:
    """BM25 index over every chunk in the vector store, rebuilt whenever the stored chunks change."""
    chunks = get_vector_store().all_chunks()
    key = tuple(sorted(c["id"] for c in chunks))
    with _index_lock:
        index = _indexes.setdefault(user_scope(), {"key": None})
        if index["key"] != key:
            index.update(key=key, chunks=chunks, bm25=BM25([tokenize(c["text"]) for c in chunks]))
        return index["chunks"], index["bm25"]


def _hit(c: dict, score: float) -> dict:
    return {"id": c["id"], "text": c["text"], "metadata": c["metadata"], "score": round(float(score), 4)}


def bm25_search(query: str, k: int, category: str | None = None) -> list[dict]:
    chunks, bm25 = _keyword_index()
    scores = bm25.scores(tokenize(query))
    order = [i for i in np.argsort(-scores) if scores[i] > 0
             and (not category or chunks[i]["metadata"].get("category") == category)]
    return [_hit(chunks[i], scores[i]) for i in order[:k]]


def vector_search(text: str, k: int, category: str | None = None) -> list[dict]:
    return get_vector_store().search(text, k, {"category": category} if category else None)


def rrf(rankings: dict[str, list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over rankers of 1 / (k + rank). Needs no score calibration."""
    fused: dict[str, dict] = {}
    for name, hits in rankings.items():
        for rank, h in enumerate(hits, 1):
            f = fused.setdefault(h["id"], {**h, "score": 0.0, "ranks": {}})
            f["score"] += 1 / (k + rank)
            f["ranks"][name] = rank
    out = sorted(fused.values(), key=lambda h: -h["score"])
    for h in out:
        h["score"] = round(h["score"], 5)
    return out


_reranker = None
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker
    with _reranker_lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(get_settings().reranker_model, device="cpu")
        return _reranker


def rerank(query: str, hits: list[dict]) -> list[dict]:
    """Cross-encoder reranking: reads query and passage together, so it is slower but more precise than bi-encoders."""
    if not hits:
        return hits
    scores = get_reranker().predict([(query, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["rerank_score"] = round(float(s), 4)
    return sorted(hits, key=lambda h: -h["rerank_score"])


def mmr(query: str, hits: list[dict], k: int, lam: float = 0.7) -> list[dict]:
    """Maximal Marginal Relevance: trade relevance against redundancy with already-selected chunks."""
    if len(hits) <= 1:
        return hits[:k]
    vecs = embed_texts([query] + [h["text"] for h in hits])
    q, docs = vecs[0], vecs[1:]
    rel = docs @ q
    if all("rerank_score" in h for h in hits):  # keep the cross-encoder's relevance, scaled to cosine's 0-1 range
        r = np.array([h["rerank_score"] for h in hits], dtype=float)
        rel = (r - r.min()) / (r.max() - r.min() or 1.0)
    chosen: list[int] = []
    rest = list(range(len(hits)))
    while rest and len(chosen) < k:
        best = max(rest, key=lambda i: lam * rel[i] - (1 - lam) * max((docs[i] @ docs[j] for j in chosen), default=0))
        chosen.append(best)
        rest.remove(best)
    return [hits[i] for i in chosen]


REWRITE_PROMPT = ("Rewrite this search query so it is specific and keyword-rich for searching technical documents. "
                  "Reply with only the rewritten query.\n\nQuery: {q}")
MULTI_PROMPT = ("Write {n} different search queries that would find documents answering the question below. "
                "Use different wording and keywords. One query per line, no numbering.\n\nQuestion: {q}")
HYDE_PROMPT = ("Write a short, factual paragraph (3-4 sentences) that answers the question as a textbook would. "
               "It is used only for retrieval.\n\nQuestion: {q}")


def needs_llm(model: str | None) -> bool:
    return (model or default_model()).startswith("echo:")


def _ask(prompt: str, model: str | None, max_tokens: int, feature: str) -> tuple[str, float]:
    res = chat([{"role": "user", "content": prompt}], model, temperature=0.2, max_tokens=max_tokens, feature=feature)
    return res.text.strip().strip('"'), res.cost_usd


def search(query: str, *, mode: str = "hybrid", k: int = 4, candidates: int = 20, rerank_results: bool = False,
           rewrite: bool = False, multi_query: bool = False, hyde: bool = False, use_mmr: bool = False,
           category: str | None = None, model: str | None = None) -> dict:
    """Run a configurable retrieval pipeline and return the results with a per-step trace."""
    trace: list[dict] = []
    cost = 0.0

    def step(name: str, start: float, detail: str = "") -> None:
        trace.append({"step": name, "ms": round((time.perf_counter() - start) * 1000, 1), "detail": detail})

    llm_steps = rewrite or multi_query or hyde
    if llm_steps and needs_llm(model):
        trace.append({"step": "LLM query steps skipped", "ms": 0.0,
                      "detail": "Query rewriting, multi-query and HyDE need an LLM; pick a local or API model."})
        rewrite = multi_query = hyde = False
    if hyde and mode == "bm25":
        trace.append({"step": "HyDE skipped", "ms": 0.0, "detail": "HyDE only changes vector search; BM25 uses the query text."})
        hyde = False

    queries = [query]
    if rewrite:
        t = time.perf_counter()
        text, c = _ask(REWRITE_PROMPT.format(q=query), model, 64, "rag-rewrite")
        cost += c
        queries = [text.splitlines()[0].strip() if text.strip() else query]
        step("Query rewrite", t, queries[0])
    if multi_query:
        t = time.perf_counter()
        text, c = _ask(MULTI_PROMPT.format(q=query, n=3), model, 160, "rag-multi-query")
        cost += c
        extra = [re.sub(r"^[\s\-*\d.)]+", "", line).strip() for line in text.splitlines()]
        queries += [q for q in extra if q and q not in queries][:3]
        step("Multi-query expansion", t, f"{len(queries)} queries")

    hyde_docs: dict[str, str] = {}
    if hyde:
        t = time.perf_counter()
        for q in queries:
            text, c = _ask(HYDE_PROMPT.format(q=q), model, 160, "rag-hyde")
            cost += c
            hyde_docs[q] = text or q
        step("HyDE: hypothetical answers", t, next(iter(hyde_docs.values()))[:200])

    rankings: dict[str, list[dict]] = {}
    for qi, q in enumerate(queries):
        tag = f" #{qi + 1}" if len(queries) > 1 else ""
        if mode in ("vector", "hybrid"):
            t = time.perf_counter()
            rankings[f"vector{tag}"] = vector_search(hyde_docs.get(q, q), candidates, category)
            step(f"Vector search{tag}", t, f"{len(rankings[f'vector{tag}'])} hits" + (" (HyDE embedding)" if hyde else ""))
        if mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            rankings[f"bm25{tag}"] = bm25_search(q, candidates, category)
            step(f"BM25 keyword search{tag}", t, f"{len(rankings[f'bm25{tag}'])} hits")

    t = time.perf_counter()
    if len(rankings) == 1:
        name, hits = next(iter(rankings.items()))
        results = [{**h, "ranks": {name: r}} for r, h in enumerate(hits, 1)]
    else:
        results = rrf(rankings)
        step("Reciprocal Rank Fusion", t, f"{len(rankings)} rankings -> {len(results)} unique chunks")
    results = results[:candidates]

    if rerank_results:
        t = time.perf_counter()
        results = rerank(query, results)
        step("Cross-encoder rerank", t, f"{len(results)} candidates scored")
    if use_mmr:
        t = time.perf_counter()
        results = mmr(query, results, k)
        step("MMR diversification", t, "lambda=0.7")

    return {"query": query, "queries": queries, "results": results[:k], "trace": trace,
            "total_ms": round(sum(s["ms"] for s in trace), 1), "cost_usd": round(cost, 6)}


PRESETS = {
    "vector": {"mode": "vector"},
    "bm25": {"mode": "bm25"},
    "hybrid": {"mode": "hybrid"},
    "hybrid+rerank": {"mode": "hybrid", "rerank_results": True},
}
