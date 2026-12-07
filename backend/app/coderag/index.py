"""Per-user code indexes: structure-aware chunks, embeddings and a code-aware BM25, saved to disk."""
import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from app.coderag.chunk import chunk_file, code_tokens
from app.config import get_settings
from app.core.auth import user_scope
from app.providers.embeddings import embed_texts
from app.rag.advanced import BM25, STOPWORDS, rrf

EMBED_CHARS = 1500
_cache: dict = {}
_lock = threading.Lock()


def _root() -> Path:
    uid = user_scope()
    return get_settings().data_dir / "coderag" / (f"users/{uid}" if uid else "shared")


def _dir(repo_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,119}", repo_id) or ".." in repo_id:
        raise ValueError("Unknown repository")
    return _root() / repo_id


def repo_id(owner: str, repo: str, ref: str | None) -> str:
    """Readable slug plus a hash of the exact owner/repo@ref, so `feature/x` and `feature-x` get different indexes."""
    key = f"{owner}/{repo}@{ref or ''}".lower()
    slug = re.sub(r"[^a-z0-9_.-]+", "-", f"{owner}-{repo}-{ref or 'default'}".lower())[:100].strip("-.")
    return f"{slug}-{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def _embed_text(c: dict) -> str:
    return f"{c['path']} {c['symbol']}\n{c['text']}"[:EMBED_CHARS]


def bm25_for(chunks: list[dict]) -> BM25:
    return BM25([code_tokens(f"{c['path']} {c['symbol']} {c['text']}") for c in chunks])


def build(files: dict[str, str], structured: bool = True, progress=None) -> dict:
    chunks = [c for p, t in sorted(files.items()) for c in chunk_file(p, t, structured)]
    for i, c in enumerate(chunks):
        c["id"] = i
    vecs = []
    for s in range(0, len(chunks), 128):
        vecs.append(embed_texts([_embed_text(c) for c in chunks[s:s + 128]]))
        if progress:
            progress(min(s + 128, len(chunks)), len(chunks))
    emb = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, 1), np.float32)
    return {"files": files, "chunks": chunks, "emb": emb, "bm25": bm25_for(chunks)}


def save(rid: str, meta: dict, idx: dict) -> dict:
    d = _dir(rid)
    tmp = d.with_name(f".{d.name}.{uuid.uuid4().hex}.tmp")  # leading dot: can't collide with a repo id
    tmp.mkdir(parents=True)
    langs: dict[str, int] = {}
    for c in idx["chunks"]:
        langs[c["language"]] = langs.get(c["language"], 0) + 1
    meta = {**meta, "id": rid, "files": len(idx["files"]), "chunks": len(idx["chunks"]), "languages": langs,
            "lines": sum(t.count("\n") + 1 for t in idx["files"].values()), "indexed_at": time.time()}
    try:
        (tmp / "files.json").write_text(json.dumps(idx["files"]))
        (tmp / "chunks.json").write_text(json.dumps(idx["chunks"]))
        np.save(tmp / "emb.npy", idx["emb"])
        (tmp / "meta.json").write_text(json.dumps(meta))
        with _lock:
            shutil.rmtree(d, ignore_errors=True)
            tmp.rename(d)
            _cache.pop((user_scope(), rid), None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return meta


def load(rid: str) -> dict:
    d = _dir(rid)
    if not (d / "meta.json").exists():
        raise ValueError(f"Repository '{rid}' is not indexed")
    key = (user_scope(), rid)
    with _lock:
        if key not in _cache:
            if len(_cache) >= 4:
                _cache.pop(next(iter(_cache)))
            chunks = json.loads((d / "chunks.json").read_text())
            _cache[key] = {"meta": json.loads((d / "meta.json").read_text()), "files": json.loads((d / "files.json").read_text()),
                           "chunks": chunks, "emb": np.load(d / "emb.npy"), "bm25": bm25_for(chunks)}
        return _cache[key]


def list_repos() -> list[dict]:
    root = _root()
    metas = [json.loads((p / "meta.json").read_text()) for p in root.iterdir()
             if not p.name.startswith(".") and (p / "meta.json").exists()] if root.exists() else []
    return sorted(metas, key=lambda m: -m["indexed_at"])


def delete(rid: str) -> None:
    d = _dir(rid)
    with _lock:
        _cache.pop((user_scope(), rid), None)
        shutil.rmtree(d, ignore_errors=True)


def _hit(c: dict, score: float) -> dict:
    return {k: c[k] for k in ("id", "path", "start", "end", "symbol", "kind", "language", "text")} | {"score": round(float(score), 4)}


def query_tokens(q: str) -> list[str]:
    return [t for t in code_tokens(q) if t not in STOPWORDS]


def search(idx: dict, query: str, mode: str = "hybrid", k: int = 8, candidates: int = 30, bm25: BM25 | None = None,
           tokens=query_tokens) -> list[dict]:
    if mode not in ("bm25", "vector", "hybrid"):
        raise ValueError("mode must be bm25, vector or hybrid")
    chunks, ranks = idx["chunks"], {}
    if not chunks:
        return []
    if mode in ("bm25", "hybrid"):
        s = (bm25 or idx["bm25"]).scores(tokens(query))
        ranks["bm25"] = [_hit(chunks[i], s[i]) for i in np.argsort(-s)[:candidates] if s[i] > 0]
    if mode in ("vector", "hybrid"):
        s = idx["emb"] @ embed_texts([query])[0]
        ranks["vector"] = [_hit(chunks[i], s[i]) for i in np.argsort(-s)[:candidates]]
    return (rrf(ranks) if mode == "hybrid" else ranks[mode])[:k]


def symbols(idx: dict, name: str, limit: int = 50) -> dict:
    """Definitions (chunk symbols) and plain-text references of an identifier."""
    if not re.fullmatch(r"[A-Za-z_][\w.]{0,100}", name):
        raise ValueError("Give an identifier such as get_store or ChromaStore.search")
    last = name.rsplit(".", 1)[-1]
    def match(symbol: str, path: str) -> bool:  # get_settings, Store.search, app.config.get_settings
        if "." not in name:
            return symbol.rsplit(".", 1)[-1] == last
        mod = re.sub(r"\.[^./]+$", "", path).replace("/", ".")
        mods = [mod, mod.removesuffix(".__init__")] if path.endswith("/__init__.py") else [mod]  # pkg/__init__.py → pkg
        return any(f"{m}.{symbol}" == name or f"{m}.{symbol}".endswith("." + name) for m in mods)

    defs = []
    for c in idx["chunks"]:
        if match(c["symbol"], c["path"]):
            defs.append(_hit(c, 1))
        for m, s, e in c.get("methods", []):  # methods of classes small enough to stay one chunk
            if match(f"{c['symbol']}.{m}", c["path"]):
                lines = idx["files"][c["path"]].splitlines()
                defs.append(_hit({**c, "symbol": f"{c['symbol']}.{m}", "kind": "method", "start": s, "end": e,
                                  "text": "\n".join(lines[s - 1:e])}, 1))
    pat = re.compile(rf"\b{re.escape(last)}\b")
    refs = []
    for path, text in sorted(idx["files"].items()):
        for n, line in enumerate(text.splitlines(), 1):
            if pat.search(line) and not any(d["path"] == path and d["start"] == n for d in defs):
                refs.append({"path": path, "line": n, "text": line.strip()[:200]})
                if len(refs) >= limit:
                    return {"definitions": defs, "references": refs, "truncated": True}
    return {"definitions": defs, "references": refs, "truncated": False}
