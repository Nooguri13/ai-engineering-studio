"""Two-tower neural recommender, compared with the classical recommenders on the same leave-last-out split.

User tower: mean of the user's history (learned item-ID embeddings + text/genre features) -> MLP.
Item tower: learned item-ID embedding + text/genre features -> MLP. Score = cosine(user, item) / temperature.
Trained with in-batch sampled softmax and logQ popularity correction (Yi et al., 2019), so it needs
no negative labels and scales to catalogs where a full softmax over every item is too expensive.
"""
import json
import math
import random
import threading
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from app.core.auth import user_data_dir, user_scope
from app.providers.embeddings import embed_texts

GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
TOPICS = ["space", "detective", "romance", "cooking", "history", "robots", "music", "sports", "horror", "travel", "finance", "fantasy"]
DATASETS = {"movielens-100k": "MovieLens 100K: 943 users rating 1,682 movies (downloaded from the Hugging Face Hub mirror)",
            "synthetic": "Synthetic: 800 users with hidden topic tastes over 500 items (offline)"}
MIN_RATING, K, HIST = 4, 10, 30


def _movielens():
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download("includeno/movielens-100k", f, repo_type="dataset")  # noqa: E731
    titles, genres = [], []
    for line in open(get("u.item"), encoding="latin-1").read().splitlines():
        f = line.split("|")
        titles.append(f[1])
        genres.append([GENRES[g] for g, v in enumerate(f[5:24]) if v == "1"])
    ratings = [tuple(map(int, line.split("\t"))) for line in open(get("u.data")).read().splitlines()]
    return titles, genres, [(u - 1, i - 1, r, t) for u, i, r, t in ratings]


def _synthetic(n_users=800, n_items=500, seed=0):
    rng = np.random.default_rng(seed)
    item_topics = [list(rng.choice(len(TOPICS), rng.integers(1, 3), replace=False)) for _ in range(n_items)]
    pop = 1 / np.arange(1, n_items + 1) ** 0.8
    rng.shuffle(pop)
    titles = [f"Item {i}: {' & '.join(TOPICS[t] for t in ts)}" for i, ts in enumerate(item_topics)]
    member = np.zeros((n_items, len(TOPICS)))
    for i, ts in enumerate(item_topics):
        member[i, ts] = 1
    ratings, t = [], 0
    for u in range(n_users):
        likes = rng.choice(len(TOPICS), 2, replace=False)
        p = pop * (0.15 + member[:, likes].sum(1))
        for i in rng.choice(n_items, int(rng.integers(8, 40)), replace=False, p=p / p.sum()):
            liked = member[i, likes].any() or rng.random() < 0.2
            t += 1
            ratings.append((u, int(i), 5 if liked else 2, t))
    return titles, [[TOPICS[t] for t in ts] for ts in item_topics], ratings


@lru_cache(maxsize=2)
def dataset(name: str) -> dict:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}")
    titles, genres, ratings = _movielens() if name == "movielens-100k" else _synthetic()
    n_users, n_items = max(r[0] for r in ratings) + 1, len(titles)
    pos: list[list[tuple[int, int]]] = [[] for _ in range(n_users)]
    for u, i, r, t in ratings:
        if r >= MIN_RATING:
            pos[u].append((t, i))
    train, val, test = [], [], []
    for p in pos:  # leave-last-out: newest positive is the test item, the one before it the validation item
        items = [i for _, i in sorted(p)]
        if len(items) >= 3:
            train.append(items[:-2]), val.append(items[-2]), test.append(items[-1])
        else:
            train.append(items), val.append(None), test.append(None)
    content = embed_texts([f"{t}. Genres: {', '.join(g)}" for t, g in zip(titles, genres)]).astype(np.float32)
    gen_vocab = sorted({g for gs in genres for g in gs})
    multi_hot = np.array([[g in gs for g in gen_vocab] for gs in genres], dtype=np.float32)
    counts = np.bincount([i for h in train for i in h], minlength=n_items).astype(np.float32)
    return {"name": name, "titles": titles, "genres": genres, "train": train, "val": val, "test": test, "content": content,
            "features": np.hstack([content, multi_hot]), "counts": counts, "n_users": n_users, "n_items": n_items,
            "n_ratings": len(ratings), "n_positive": int(sum(len(p) for p in pos))}


# ---------- classical baselines: each returns item scores for a history ----------

def popularity_scores(d: dict, history: list[int]) -> np.ndarray:
    return d["counts"].copy()


def classical_scores(d: dict, history: list[int]) -> np.ndarray:
    """The Recommendations page's recommender: content profile (embedding mean) 80% + popularity 20%."""
    if not history:
        return popularity_scores(d, history)
    profile = d["content"][history].sum(0)
    profile /= np.linalg.norm(profile) or 1
    return 0.8 * (d["content"] @ profile) + 0.2 * d["counts"] / (d["counts"].max() or 1)


@lru_cache(maxsize=2)
def _item_sim(name: str) -> np.ndarray:
    d = dataset(name)
    x = np.zeros((len(d["train"]), d["n_items"]), dtype=np.float32)
    for u, h in enumerate(d["train"]):
        x[u, h] = 1
    co = x.T @ x
    norm = np.sqrt(np.diag(co)) + 1e-6
    sim = co / norm[:, None] / norm[None, :]
    np.fill_diagonal(sim, 0)
    return sim


def itemknn_scores(d: dict, history: list[int]) -> np.ndarray:
    """Item-based collaborative filtering: cosine similarity of items' co-occurrence across users."""
    return _item_sim(d["name"])[history].sum(0) if history else popularity_scores(d, history)


# ---------- two-tower model ----------

class TwoTower(nn.Module):
    def __init__(self, n_items: int, features: np.ndarray, dim: int = 64, temperature: float = 0.05):
        super().__init__()
        self.register_buffer("feat", torch.tensor(features))
        self.pad, self.temperature = n_items, temperature
        self.item_id = nn.Embedding(n_items, dim)
        self.hist_id = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.item_feat, self.hist_feat = nn.Linear(features.shape[1], dim), nn.Linear(features.shape[1], dim)
        self.item_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.user_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        nn.init.normal_(self.item_id.weight, std=0.05)
        nn.init.normal_(self.hist_id.weight, std=0.05)

    def items(self, idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = torch.arange(self.item_id.num_embeddings) if idx is None else idx
        x = torch.cat([self.item_id(idx), self.item_feat(self.feat[idx])], -1)
        return nn.functional.normalize(self.item_mlp(x), dim=-1)

    def users(self, hist: torch.Tensor) -> torch.Tensor:
        """hist: (B, H) item ids padded with `pad`."""
        mask = (hist != self.pad).float().unsqueeze(-1)
        n = mask.sum(1).clamp(min=1)
        ids = (self.hist_id(hist) * mask).sum(1) / n
        feat = (self.hist_feat(self.feat[hist.clamp(max=self.pad - 1)]) * mask).sum(1) / n
        return nn.functional.normalize(self.user_mlp(torch.cat([ids, feat], -1)), dim=-1)


def _pad(histories: list[list[int]], pad: int) -> torch.Tensor:
    h = max(1, max(map(len, histories)))
    return torch.tensor([x + [pad] * (h - len(x)) for x in histories])


def _examples(train: list[list[int]], rng: random.Random) -> list[tuple[list[int], int]]:
    """Every training positive becomes a target; the user's other positives (up to HIST) are the input history."""
    out = []
    for h in train:
        for j, target in enumerate(h):
            rest = h[:j] + h[j + 1:]
            if rest:
                out.append((rng.sample(rest, min(HIST, len(rest))), target))
    rng.shuffle(out)
    return out


def twotower_scores(model: TwoTower, items: torch.Tensor, d: dict, history: list[int]) -> np.ndarray:
    if not history:
        return popularity_scores(d, history)
    with torch.no_grad():
        return (items @ model.users(_pad([history[-HIST:]], model.pad))[0]).numpy()


def train_model(d: dict, epochs: int = 10, dim: int = 64, batch: int = 512, lr: float = 3e-3, seed: int = 0,
                on_epoch=None, stop: threading.Event | None = None) -> TwoTower:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TwoTower(d["n_items"], d["features"], dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    log_q = torch.tensor(np.log((d["counts"] + 1) / (d["counts"] + 1).sum()))
    for epoch in range(1, epochs + 1):
        model.train()
        total, steps = 0.0, 0
        ex = _examples(d["train"], rng)
        for s in range(0, len(ex), batch):
            if stop is not None and stop.is_set():
                return model
            part = ex[s:s + batch]
            targets = torch.tensor([t for _, t in part])
            u, v = model.users(_pad([h for h, _ in part], model.pad)), model.items(targets)
            logits = u @ v.T / model.temperature - log_q[targets][None, :]  # logQ: popular items appear as negatives more often
            same = targets[None, :] == targets[:, None]  # the same item twice in a batch is not a negative
            logits = logits.masked_fill(same & ~torch.eye(len(part), dtype=torch.bool), -1e9)
            loss = nn.functional.cross_entropy(logits, torch.arange(len(part)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, steps = total + loss.item(), steps + 1
        if on_epoch:
            model.eval()
            on_epoch(epoch, total / max(steps, 1), evaluate(d, _scorer(model, d), "val")["recall"])
    model.eval()
    return model


def _scorer(model: TwoTower, d: dict):
    with torch.no_grad():
        items = model.items()
    return lambda d_, h: twotower_scores(model, items, d_, h)


def evaluate(d: dict, scorer, split: str = "test") -> dict:
    hits, ndcg, cold_hits, cold_n, shown, start = 0, 0.0, 0, 0, set(), time.perf_counter()
    users = [u for u, t in enumerate(d[split]) if t is not None]
    for u in users:
        history, target = d["train"][u], d[split][u]
        s = np.asarray(scorer(d, history), dtype=np.float64).copy()
        s[history] = -np.inf
        top = np.argpartition(-s, K)[:K]
        top = top[np.argsort(-s[top])]
        shown.update(top.tolist())
        rank = int((s >= s[target]).sum())  # ties count against the held-out item, so a tie never earns credit
        cold = d["counts"][target] <= 5
        cold_n += int(cold)
        if rank <= K:
            hits += 1
            ndcg += 1 / math.log2(rank + 1)
            cold_hits += cold
    n = max(len(users), 1)
    return {"recall": round(hits / n, 4), "ndcg": round(ndcg / n, 4), "coverage": round(len(shown) / d["n_items"], 4),
            "cold_recall": round(float(cold_hits / cold_n), 4) if cold_n else None, "cold_users": int(cold_n), "users": len(users),
            "ms_per_user": round((time.perf_counter() - start) * 1000 / n, 3)}


# ---------- background training job, one per user ----------

_jobs: dict[str | None, dict] = {}
_models: dict[tuple[str | None, str], TwoTower] = {}
_running = threading.Lock()


def status() -> dict:
    job = _jobs.get(user_scope())
    if job is None:
        saved = user_data_dir() / "twotower.json"
        return {"state": "idle", **(json.loads(saved.read_text()) if saved.exists() else {})}
    return {k: v for k, v in job.items() if k != "stop"}


def stop() -> None:
    job = _jobs.get(user_scope())
    if job and job["state"] == "running":
        job["stop"].set()


def run_job(name: str, epochs: int, dim: int) -> None:
    """Call in a background thread; caller must hold `_running`."""
    uid = user_scope()
    job = _jobs[uid] = {"state": "running", "dataset": name, "epochs": epochs, "dim": dim, "stage": "loading data",
                        "curve": [], "stop": threading.Event()}
    try:
        d = dataset(name)
        job["stage"] = "training"
        start = time.perf_counter()
        model = train_model(d, epochs, dim, on_epoch=lambda e, loss, rec: job["curve"].append(
            {"epoch": e, "loss": round(loss, 4), "val_recall": rec}), stop=job["stop"])
        if job["stop"].is_set():
            job.update(state="stopped", stage="stopped")
            return
        train_s = time.perf_counter() - start
        job["stage"] = "evaluating"
        scorers = {"Popularity": popularity_scores, "Classical (content 80% + popularity 20%)": classical_scores,
                   "Item-kNN collaborative filtering": itemknn_scores, "Two-tower": _scorer(model, d)}
        rows = [{"method": m, **evaluate(d, s)} for m, s in scorers.items()]
        if job["stop"].is_set():
            job.update(state="stopped", stage="stopped")
            return
        _models[(uid, name)] = model
        result = {"dataset": name, "epochs": epochs, "dim": dim, "train_seconds": round(train_s, 1), "rows": rows,
                  "curve": job["curve"], "stats": {k: d[k] for k in ("n_users", "n_items", "n_ratings", "n_positive")},
                  "params": sum(p.numel() for p in model.parameters()), "feature_dim": int(d["features"].shape[1])}
        torch.save(model.state_dict(), user_data_dir() / f"twotower-{name}.pt")
        (user_data_dir() / f"twotower-{name}.json").write_text(json.dumps({"result": result}))
        (user_data_dir() / "twotower.json").write_text(json.dumps({"result": result}))
        job.update(state="done", stage="done", result=result)
    except Exception as e:  # noqa: BLE001
        job.update(state="error", stage="error", error=str(e))
    finally:
        _running.release()


def _model(name: str) -> TwoTower | None:
    key = (user_scope(), name)
    if key not in _models:
        path, saved = user_data_dir() / f"twotower-{name}.pt", user_data_dir() / f"twotower-{name}.json"
        if not path.exists() or not saved.exists():
            return None
        meta, d = json.loads(saved.read_text())["result"], dataset(name)
        if meta.get("feature_dim") != d["features"].shape[1]:
            return None  # trained with another embedding model; retrain to use the two-tower list again
        m = TwoTower(d["n_items"], d["features"], meta["dim"])
        try:
            m.load_state_dict(torch.load(path))
        except (RuntimeError, KeyError):
            return None
        _models[key] = m.eval()
    return _models[key]


def search_items(name: str, q: str, k: int = 20) -> list[dict]:
    d, q = dataset(name), q.lower().strip()
    hits = [i for i, t in enumerate(d["titles"]) if q in t.lower()] if q else list(np.argsort(-d["counts"])[:k])
    hits.sort(key=lambda i: -d["counts"][i])
    return [_item(d, int(i)) for i in hits[:k]]


def _item(d: dict, i: int, score: float | None = None) -> dict:
    out = {"id": i, "title": d["titles"][i], "genres": d["genres"][i], "count": int(d["counts"][i])}
    return out | ({"score": round(float(score), 4)} if score is not None else {})


def recommend(name: str, history: list[int], k: int = 10) -> dict:
    d = dataset(name)
    if any(not 0 <= i < d["n_items"] for i in history):
        raise ValueError("Unknown item id")
    scorers = {"classical": classical_scores, "itemknn": itemknn_scores, "popularity": popularity_scores}
    model = _model(name)
    if model is not None:
        scorers["twotower"] = _scorer(model, d)
    out = {}
    for m, f in scorers.items():
        s = np.asarray(f(d, history), dtype=np.float64).copy()
        s[history] = -np.inf
        out[m] = [_item(d, int(i), s[i]) for i in np.argsort(-s)[:k]]
    return {"lists": out, "trained": model is not None}
