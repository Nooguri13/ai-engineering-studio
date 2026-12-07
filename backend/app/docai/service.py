"""Document AI service: analyse uploads/samples, keep results per user, benchmark parsers, feed the knowledge base."""
import json
import re
import threading
import time
import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.core.auth import user_data_dir
from app.docai import layout

SAMPLES = Path(__file__).resolve().parents[2] / "sample_data" / "docai"
MAX_BYTES = 20 * 1024 * 1024
_SLOTS = threading.BoundedSemaphore(2)  # OCR is CPU-heavy; at most two analyses at once
class Busy(Exception):
    pass


NAME = re.compile(r"[A-Za-z0-9._ -]{1,120}")


def docs_dir() -> Path:
    d = user_data_dir() / "docai"
    d.mkdir(parents=True, exist_ok=True)
    return d


def doc_path(doc_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", doc_id):
        raise FileNotFoundError(doc_id)
    p = docs_dir() / doc_id
    if not (p / "result.json").exists():
        raise FileNotFoundError(doc_id)
    return p


def samples() -> list[dict]:
    truth = json.loads((SAMPLES / "truth.json").read_text())
    return [{"name": n, "bytes": (SAMPLES / n).stat().st_size, "has_text_layer": "scanned" not in n,
             "tables": len(t["tables"])} for n, t in truth.items()]


def analyze(name: str, data: bytes, ocr: str = "auto") -> dict:
    if len(data) > MAX_BYTES:
        raise ValueError("Files are limited to 20 MB")
    if not NAME.fullmatch(name):
        name = "document" + Path(name).suffix[:5]
    is_pdf = data[:5] == b"%PDF-"
    if not _SLOTS.acquire(timeout=60):
        raise Busy("The document analyser is busy; try again in a minute")
    try:
        t = time.perf_counter()
        pages, previews = layout.analyze_pdf(data, ocr) if is_pdf else layout.analyze_image(data)
        ms = int((time.perf_counter() - t) * 1000)
    finally:
        _SLOTS.release()
    doc_id = uuid.uuid4().hex[:12]
    d = docs_dir() / doc_id
    d.mkdir()
    for i, img in enumerate(previews):
        img.save(d / f"page-{i + 1}.png", optimize=True)
    blocks = [b for p in pages for b in p.blocks]
    fields: dict = {}
    for p in pages:
        fields.update({k: v for k, v in p.fields.items() if k not in fields})
    result = {
        "id": doc_id, "name": name, "kind": "pdf" if is_pdf else "image", "created": time.time(), "ocr_mode": ocr,
        "pages": [{"n": p.n, "width": p.width, "height": p.height, "method": p.method, "ocr_confidence": p.ocr_confidence,
                   "ms": p.ms, "blocks": p.blocks} for p in pages],
        "fields": fields, "markdown": layout.to_markdown(pages),
        "plain_text": layout.plain_text(data) if is_pdf else None,
        "stats": {"pages": len(pages), "ms": ms, "blocks": len(blocks), "ocr_pages": sum(p.method == "ocr" for p in pages),
                  "tables": sum(b["type"] == "table" for b in blocks), "headings": sum(b["type"] == "heading" for b in blocks)},
        "kb_doc_id": None,
    }
    (d / "result.json").write_text(json.dumps(result))
    return result


def _kb_ids() -> set[str] | None:
    """Document ids in the knowledge base, or None when it can't be reached (saved results still load)."""
    from app.rag.vectorstore import get_vector_store

    try:
        return {d["doc_id"] for d in get_vector_store().documents()}
    except Exception:  # noqa: BLE001
        return None


def _fresh(r: dict, kb: set[str] | None) -> dict:
    """Forget the knowledge-base link once that document was deleted from the knowledge base."""
    if r["kb_doc_id"] and kb is not None and r["kb_doc_id"] not in kb:
        r["kb_doc_id"] = None
    return r


def load(doc_id: str) -> dict:
    return _fresh(json.loads((doc_path(doc_id) / "result.json").read_text()), _kb_ids())


def list_docs() -> list[dict]:
    out, kb = [], _kb_ids()
    for f in docs_dir().glob("*/result.json"):
        r = _fresh(json.loads(f.read_text()), kb)
        out.append({k: r[k] for k in ("id", "name", "kind", "created", "stats", "kb_doc_id")})
    return sorted(out, key=lambda r: r["created"], reverse=True)


def delete(doc_id: str) -> None:
    import shutil

    shutil.rmtree(doc_path(doc_id))


# ---------- knowledge base ----------

def kb_chunks(result: dict) -> list[tuple[str, dict]]:
    """Section-aware chunks: text is split under its heading, and each table is its own chunk with the section
    title and caption, so a question about one figure retrieves the whole table."""
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    out: list[tuple[str, dict]] = []
    section, caption, buf, buf_page = result["name"], "", [], 1

    def flush():
        if buf:
            for c in splitter.split_text("\n\n".join(buf)):
                out.append((f"{section}\n{c}", {"page": buf_page, "kind": "text"}))
            buf.clear()

    for p in result["pages"]:
        for b in p["blocks"]:
            t = b["type"]
            if t in ("header", "footer"):
                continue
            if t in ("title", "heading"):
                flush()
                section, buf_page = b["text"], p["n"]
            elif t == "caption":
                caption = b["text"]
            elif t == "table":
                flush()
                out.append((f"{section}\n{caption}\n{layout._md_table(b['rows'])}".replace("\n\n", "\n"), {"page": p["n"], "kind": "table"}))
                caption = ""
            else:
                if not buf:
                    buf_page = p["n"]
                buf.append(b["text"])
    flush()
    if result["fields"]:
        out.append(("Fields\n" + "\n".join(f"{k}: {v}" for k, v in result["fields"].items()), {"page": 1, "kind": "fields"}))
    return out


def add_to_kb(doc_id: str) -> dict:
    from app.rag.ingest import ingest_chunks

    d = doc_path(doc_id)
    result = load(doc_id)
    if result["kb_doc_id"]:
        raise FileExistsError("This document is already in the knowledge base")
    chunks = kb_chunks(result)
    out = ingest_chunks([c for c, _ in chunks], [m for _, m in chunks], result["name"], result["markdown"])
    result["kb_doc_id"] = out["doc_id"]
    (d / "result.json").write_text(json.dumps(result))
    return out | {"tables": sum(m["kind"] == "table" for _, m in chunks)}


# ---------- benchmark ----------

def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.,%][0-9]+)*%?", t.lower())


def ordered_recall(truth: list[str], got: list[str]) -> float:
    """Share of the true words recovered in the right order (longest common subsequence / true length)."""
    if not truth:
        return 1.0
    prev = [0] * (len(got) + 1)
    for a in truth:
        cur = [0]
        for j, b in enumerate(got):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1] / len(truth)


def _norm(c: str) -> str:
    return re.sub(r"\s+", "", c.lower()).replace(":", ".")


def table_accuracy(truth: list[list[list[str]]], got: list[list[list[str]]]) -> float:
    """Share of true table cells found at the same row and column of the best-matching extracted table."""
    total = sum(len(r) for t in truth for r in t)
    hit = 0
    for t in truth:
        best = 0
        for g in got:
            best = max(best, sum(1 for i, r in enumerate(t) for j, c in enumerate(r)
                                 if i < len(g) and j < len(g[i]) and _norm(g[i][j]) == _norm(c)))
        hit += best
    return hit / total if total else 1.0


def benchmark() -> dict:
    if not _SLOTS.acquire(timeout=60):
        raise Busy("The document analyser is busy; try again in a minute")
    try:
        return _benchmark()
    finally:
        _SLOTS.release()


def _benchmark() -> dict:
    truth = json.loads((SAMPLES / "truth.json").read_text())
    rows = []
    for name, t in truth.items():
        data = (SAMPLES / name).read_bytes()
        body = _words(" ".join([t["title"], *t["headings"], *t["paragraphs"]])) if t["paragraphs"] else []
        tick = time.perf_counter()
        plain = layout.plain_text(data)
        rows.append({"document": name, "method": "Plain text (pypdf)", "ms": int((time.perf_counter() - tick) * 1000),
                     "reading_order": round(ordered_recall(body, _words(plain)), 3) if body else None,
                     "table_cells": 0.0, "characters": len(plain.strip())})
        tick = time.perf_counter()
        pages, _ = layout.analyze_pdf(data, "auto")
        md = layout.to_markdown(pages)
        tables = [b["rows"] for p in pages for b in p.blocks if b["type"] == "table"]
        text = " ".join(b["text"] for p in pages for b in p.blocks if b["type"] not in ("table", "header", "footer"))
        method = "Layout + OCR (RapidOCR)" if any(p.method == "ocr" for p in pages) else "Layout-aware (pdfplumber)"
        rows.append({"document": name, "method": method, "ms": int((time.perf_counter() - tick) * 1000),
                     "reading_order": round(ordered_recall(body, _words(text)), 3) if body else None,
                     "table_cells": round(table_accuracy(t["tables"], tables), 3), "characters": len(md)})
    return {"results": rows}
