"""Two-tier LLM response cache: exact hash match first, then semantic match (cosine similarity of embeddings).
Entries are scoped by model and temperature, expire after a TTL, and record the cost/latency they save."""
import hashlib
import time

import numpy as np

from app.llmops import db
from app.providers.embeddings import embed_texts

TTL_S = 24 * 3600
MAX_ENTRIES = 2000


def _scope(model: str, temperature: float, namespace: str = "") -> str:
    return f"{namespace}|{model}|{temperature:.2f}"


def _key(scope: str, prompt: str) -> str:
    return hashlib.sha256(f"{scope}\n{prompt}".encode()).hexdigest()


def lookup(prompt: str, model: str, temperature: float, threshold: float = 0.92, namespace: str = "") -> dict | None:
    scope = _scope(model, temperature, namespace)
    cutoff = time.time() - TTL_S
    rows = db.query("SELECT * FROM cache WHERE key = ? AND created > ?", (_key(scope, prompt), cutoff))
    hit, kind, sim = (rows[0], "exact", 1.0) if rows else (None, None, 0.0)
    if hit is None and threshold < 1.0:
        rows = db.query("SELECT * FROM cache WHERE model = ? AND created > ?", (scope, cutoff))
        q = embed_texts([prompt])[0].astype(np.float32) if rows else None
        rows = [r for r in rows if len(r["embedding"]) == q.nbytes]  # entries from a different embedder can't compare
        if rows:
            mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            sims = mat @ q
            i = int(np.argmax(sims))
            sim = float(sims[i])
            if sim >= threshold:
                hit, kind = rows[i], "semantic"
    if hit is None:
        return {"hit": False, "best_similarity": round(sim, 4)}
    db.execute("UPDATE cache SET hits = hits + 1 WHERE id = ?", (hit["id"],))
    return {"hit": True, "kind": kind, "similarity": round(sim, 4), "response": hit["response"],
            "cached_prompt": hit["prompt"], "saved_cost_usd": hit["cost_usd"], "saved_latency_ms": hit["latency_ms"]}


def store(prompt: str, model: str, temperature: float, response: str, cost_usd: float, latency_ms: float,
          namespace: str = "") -> None:
    scope = _scope(model, temperature, namespace)
    emb = embed_texts([prompt])[0].astype(np.float32).tobytes()
    db.execute("INSERT INTO cache (key, model, prompt, response, embedding, cost_usd, latency_ms, created) "
               "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               (_key(scope, prompt), scope, prompt, response, emb, cost_usd, latency_ms, time.time()))
    db.execute("DELETE FROM cache WHERE id NOT IN (SELECT id FROM cache ORDER BY created DESC LIMIT ?)", (MAX_ENTRIES,))


def stats() -> dict:
    r = db.query("SELECT COUNT(*) AS n, COALESCE(SUM(hits), 0) AS hits, COALESCE(SUM(hits * cost_usd), 0) AS cost, "
                 "COALESCE(SUM(hits * latency_ms), 0) AS ms FROM cache")[0]
    return {"entries": r["n"], "hits": r["hits"], "saved_cost_usd": round(r["cost"], 6),
            "saved_latency_s": round(r["ms"] / 1000, 2), "ttl_hours": TTL_S / 3600}


def clear() -> None:
    db.execute("DELETE FROM cache")
