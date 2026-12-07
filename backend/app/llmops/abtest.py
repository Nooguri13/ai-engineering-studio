"""A/B experiments for prompt versions: offline paired evaluation with bootstrap CIs, plus sticky online bucketing."""
import contextvars
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.llmops import prompts
from app.providers.llm import chat

DATASET = Path(__file__).resolve().parents[2] / "sample_data" / "llmops_dataset.json"


def load_dataset() -> list[dict]:
    return json.loads(DATASET.read_text())


def score(answer: str, expected: list[str]) -> float:
    """1 if any expected keyword appears (case-insensitive), else 0: a cheap, deterministic offline metric."""
    a = answer.lower()
    return 1.0 if any(e.lower() in a for e in expected) else 0.0


def assign(user_id: str, experiment: str, split: float = 0.5) -> str:
    """Deterministic bucketing: the same user always lands in the same arm, with no state to store."""
    h = int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "A" if h < split else "B"


def bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of mean(B) - mean(A): returns (diff, 95% CI low, 95% CI high)."""
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def run(name: str, version_a: int, version_b: int, model: str, items: list[dict] | None = None) -> dict:
    items = items or load_dataset()
    arms = {"A": prompts.get_version(name, version_a), "B": prompts.get_version(name, version_b)}

    def call(arm: str, item: dict) -> dict:
        p = arms[arm]
        r = chat([{"role": "user", "content": prompts.render(p["template"], item)}], model,
                 temperature=p["temperature"] or 0.0, max_tokens=120, feature=f"abtest-{arm}")
        return {"answer": r.text, "score": score(r.text, item["expected"]), "latency_ms": r.latency_ms,
                "cost_usd": r.cost_usd, "tokens": r.input_tokens + r.output_tokens}

    jobs = [(arm, i, item) for i, item in enumerate(items) for arm in "AB"]
    ctx = contextvars.copy_context()  # workers must see the signed-in user (quota, usage log); one copy per call
    with ThreadPoolExecutor(max_workers=1 if model.startswith("local:") else 4) as ex:
        results = list(ex.map(lambda j: ctx.copy().run(call, j[0], j[2]), jobs))
    rows = [{"question": item["question"], "A": results[2 * i], "B": results[2 * i + 1]} for i, item in enumerate(items)]
    summary = {}
    for arm in "AB":
        rs = [r[arm] for r in rows]
        summary[arm] = {"version": arms[arm]["version"], "accuracy": round(sum(r["score"] for r in rs) / len(rs), 3),
                        "avg_latency_ms": round(sum(r["latency_ms"] for r in rs) / len(rs), 1),
                        "avg_tokens": round(sum(r["tokens"] for r in rs) / len(rs), 1),
                        "cost_usd": round(sum(r["cost_usd"] for r in rs), 6)}
    diff, lo, hi = bootstrap_diff([r["A"]["score"] for r in rows], [r["B"]["score"] for r in rows])
    winner = "B" if lo > 0 else "A" if hi < 0 else None
    return {"prompt": name, "model": model, "n": len(rows), "summary": summary, "rows": rows,
            "diff": round(diff, 3), "ci95": [round(lo, 3), round(hi, 3)], "winner": winner,
            "verdict": (f"Version {summary[winner]['version']} wins: the 95% CI of the accuracy difference excludes 0."
                        if winner else "No significant difference: the 95% CI includes 0. Collect more examples.")}
