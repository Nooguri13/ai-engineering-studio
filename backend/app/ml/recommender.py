"""Hybrid recommendation system: content-based (embeddings) + collaborative signal (user interactions)."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core.storage import get_store
from app.providers.embeddings import embed_texts

CATALOG_PATH = Path(__file__).resolve().parents[2] / "sample_data" / "catalog.json"


@lru_cache
def catalog() -> tuple[list[dict], np.ndarray]:
    items = json.loads(CATALOG_PATH.read_text())
    vecs = embed_texts([f"{i['title']}. {i['description']} Tags: {', '.join(i['tags'])}" for i in items])
    return items, vecs


def similar_items(item_id: str, k: int = 5) -> list[dict]:
    items, vecs = catalog()
    idx = next(i for i, it in enumerate(items) if it["id"] == item_id)
    sims = vecs @ vecs[idx]
    order = [i for i in np.argsort(-sims) if i != idx][:k]
    return [{**items[i], "score": round(float(sims[i]), 4)} for i in order]


def search(query: str, k: int = 5) -> list[dict]:
    items, vecs = catalog()
    sims = vecs @ embed_texts([query])[0]
    return [{**items[i], "score": round(float(sims[i]), 4)} for i in np.argsort(-sims)[:k]]


def record_interaction(user_id: str, item_id: str, action: str) -> None:
    get_store().insert("interactions", {"user_id": user_id, "item_id": item_id, "action": action})


WEIGHTS = {"view": 1.0, "like": 3.0, "complete": 4.0, "dislike": -3.0}


def recommend_for_user(user_id: str, k: int = 6) -> dict:
    items, vecs = catalog()
    id_to_idx = {it["id"]: i for i, it in enumerate(items)}
    events = [e for e in get_store().find("interactions", 5000) if e["user_id"] == user_id]
    if not events:
        pop = popularity()
        order = sorted(range(len(items)), key=lambda i: -pop.get(items[i]["id"], 0) - items[i].get("rating", 0))
        return {"strategy": "cold-start (popularity)", "items": [items[i] for i in order[:k]]}

    profile = np.zeros(vecs.shape[1])
    seen = set()
    for e in events:
        if e["item_id"] in id_to_idx:
            profile += WEIGHTS.get(e["action"], 1.0) * vecs[id_to_idx[e["item_id"]]]
            seen.add(e["item_id"])
    profile /= np.linalg.norm(profile) or 1
    content = vecs @ profile
    pop = popularity()
    max_pop = max(pop.values(), default=0) or 1
    scores = 0.8 * content + 0.2 * np.array([pop.get(it["id"], 0) / max_pop for it in items])
    order = [i for i in np.argsort(-scores) if items[i]["id"] not in seen][:k]
    return {"strategy": "hybrid (content 80% + popularity 20%)",
            "items": [{**items[i], "score": round(float(scores[i]), 4)} for i in order],
            "history": len(events)}


def popularity() -> dict[str, float]:
    pop: dict[str, float] = {}
    for e in get_store().find("interactions", 5000):
        pop[e["item_id"]] = pop.get(e["item_id"], 0) + max(WEIGHTS.get(e["action"], 1.0), 0)
    return pop
