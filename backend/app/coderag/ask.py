"""Answer questions about an indexed repository with cited snippets, and benchmark the retrievers."""
import json
import re
from functools import lru_cache
from pathlib import Path

from app.coderag import index, repo
from app.config import get_settings
from app.rag.advanced import BM25, tokenize

EVAL = Path(__file__).resolve().parents[2] / "sample_data" / "code_eval.json"
CITE = re.compile(r"\[([\w./@+-]+\.?\w*):(\d+)(?:-(\d+))?\]")
SYSTEM = ("You answer questions about the {repo} codebase using only the numbered code snippets. "
          "Name the files, functions and classes involved and explain how they work together. "
          "Cite every claim with the snippet's location exactly as written in its header, like [path/to/file.py:12-40]. "
          "If the snippets don't contain the answer, say so instead of guessing.")


def messages(repo_name: str, question: str, hits: list[dict]) -> list[dict]:
    ctx = "\n\n".join(f"[{i}] [{h['path']}:{h['start']}-{h['end']}] {h['symbol']}\n```{h['language']}\n{h['text'][:2500]}\n```"
                      for i, h in enumerate(hits, 1))
    return [{"role": "system", "content": SYSTEM.format(repo=repo_name)},
            {"role": "user", "content": f"Snippets:\n{ctx}\n\nQuestion: {question}"}]


def extractive(hits: list[dict]) -> str:
    return "No LLM selected, so here are the most relevant code locations:\n" + "\n".join(
        f"- [{h['path']}:{h['start']}-{h['end']}] {h['symbol'] or h['kind']}" for h in hits)


def check_citations(answer: str, hits: list[dict], files: dict[str, str]) -> list[dict]:
    """Each [path:lines] citation: does it point at a retrieved snippet, or at least at real lines of a real file?"""
    out = []
    for m in CITE.finditer(answer):
        path, a = m.group(1), int(m.group(2))
        b = int(m.group(3) or a)
        exists = path in files and 1 <= a <= b <= files[path].count("\n") + 1
        retrieved = exists and any(h["path"] == path and a <= h["end"] and b >= h["start"] for h in hits)
        out.append({"citation": m.group(0), "path": path, "start": a, "end": b, "retrieved": retrieved, "exists": exists})
    return out


def _rank(hits: list[dict], paths: list[str]) -> int | None:
    seen = []
    for h in hits:
        if h["path"] not in seen:
            seen.append(h["path"])
    return next((i + 1 for i, p in enumerate(seen) if p in paths), None)


@lru_cache(maxsize=2)
def _benchmark(embedding: str) -> dict:
    files, qs = repo.studio_files(), json.loads(EVAL.read_text())
    rows = []
    for structured in (True, False):
        idx = index.build(files, structured)
        plain = BM25([tokenize(c["text"]) for c in idx["chunks"]])
        runs = {"bm25_plain": lambda q: index.search(idx, q, "bm25", 10, bm25=plain, tokens=tokenize),
                "bm25": lambda q: index.search(idx, q, "bm25", 10),
                "vector": lambda q: index.search(idx, q, "vector", 10),
                "hybrid": lambda q: index.search(idx, q, "hybrid", 10)}
        for name, run in runs.items():
            ranks = [_rank(run(q["question"]), q["paths"]) for q in qs]
            rows.append({"chunking": "structure" if structured else "60-line windows", "retriever": name,
                         "chunks": len(idx["chunks"]),
                         "hit1": round(sum(r == 1 for r in ranks) / len(qs), 3),
                         "hit3": round(sum(r is not None and r <= 3 for r in ranks) / len(qs), 3),
                         "mrr": round(sum(1 / r for r in ranks if r) / len(qs), 3),
                         "misses": [q["question"] for q, r in zip(qs, ranks) if r is None or r > 3]})
    return {"questions": len(qs), "files": len(files), "embedding": embedding, "rows": rows}


def benchmark() -> dict:
    s = get_settings()
    return _benchmark(s.openai_embedding_model if s.embedding_provider == "openai" else s.local_embedding_model)
