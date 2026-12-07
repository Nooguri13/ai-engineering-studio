"""Layout analysis: turns PDF pages or images into typed blocks (title, heading, paragraph, list, caption,
table, header, footer) in reading order.

Digital pages use the PDF's text layer (pdfplumber words with font sizes and ruled-table detection).
Pages without a text layer are rendered and read with OCR (RapidOCR, ONNX on CPU); ruled tables on them
are found from the drawn grid lines with OpenCV. Both paths produce the same "segments" (a run of text on
one line with a box and a size), so the reading-order and block logic below is shared.
"""
import io
import itertools
import re
import statistics
import threading
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from PIL import Image

OCR_SCALE = 2.0          # render scanned pages at 144 dpi for OCR
VIEW_SCALE = 1.5         # page preview resolution
MARGIN = 0.06            # top/bottom share of the page treated as running header/footer
MIN_TEXT_CHARS = 25      # fewer extractable characters than this means the page is a scan
MAX_PIXELS = 16_000_000  # a rendered page never exceeds this, however large its declared size
PDFIUM = threading.Lock()  # PDFium is not thread-safe, even across separate documents


@dataclass
class Seg:
    x0: float
    top: float
    x1: float
    bottom: float
    text: str
    size: float
    bold: bool = False
    conf: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Table:
    bbox: tuple
    rows: list[list[str]]


@dataclass
class PageResult:
    n: int
    width: float
    height: float
    method: str
    blocks: list[dict] = field(default_factory=list)
    fields: dict = field(default_factory=dict)
    ocr_confidence: float | None = None
    ms: int = 0


# ---------- text-layer extraction ----------

def _pdf_segments(page) -> tuple[list[Seg], list[Table]]:
    tables = [Table(t.bbox, [[(c or "").strip() for c in row] for row in t.extract()])
              for t in page.find_tables({"vertical_strategy": "lines", "horizontal_strategy": "lines"})]
    tables = [t for t in tables if len(t.rows) >= 2 and max(map(len, t.rows)) >= 2]
    words = page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False)
    words = [w for w in words if not any(_inside((w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2, t.bbox) for t in tables)]
    segs: list[Seg] = []
    for line in _group_lines(words, key=lambda w: w["top"], tol=2.5):
        line.sort(key=lambda w: w["x0"])
        cur = [line[0]]
        for w in line[1:]:
            gap = w["x0"] - cur[-1]["x1"]
            if gap > max(3.0, 1.2 * w["size"]):  # a wide gap is a column gutter, not a space
                segs.append(_merge(cur))
                cur = [w]
            else:
                cur.append(w)
        segs.append(_merge(cur))
    return segs, tables


def _merge(words: list[dict]) -> Seg:
    return Seg(min(w["x0"] for w in words), min(w["top"] for w in words), max(w["x1"] for w in words),
               max(w["bottom"] for w in words), " ".join(w["text"] for w in words),
               round(statistics.median(w["size"] for w in words), 1),
               bold=sum("bold" in w["fontname"].lower() for w in words) > len(words) / 2)


def _group_lines(items: list, key, tol: float) -> list[list]:
    lines: list[list] = []
    for it in sorted(items, key=key):
        if lines and abs(key(it) - key(lines[-1][0])) <= tol:
            lines[-1].append(it)
        else:
            lines.append([it])
    return lines


def _inside(x: float, y: float, bbox: tuple) -> bool:
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


# ---------- OCR path ----------

@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _ruled_tables(gray: np.ndarray) -> list[tuple]:
    """Grid cells of ruled tables, from long horizontal and vertical strokes (image pixels)."""
    import cv2

    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = gray.shape
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 12), 1)))
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 60))))
    grid = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grid)
    out = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < w * 0.2 or bh < 30:
            continue
        ys = _line_positions(horiz[y:y + bh, x:x + bw].sum(axis=1), bw * 255 * 0.5)
        xs = _line_positions(vert[y:y + bh, x:x + bw].sum(axis=0), bh * 255 * 0.5)
        if len(ys) >= 3 and len(xs) >= 3:
            out.append(((x, y, x + bw, y + bh), [y + v for v in ys], [x + v for v in xs]))
    return out


def _line_positions(profile: np.ndarray, threshold: float) -> list[int]:
    pos, run = [], []
    for i, v in enumerate(profile):
        if v >= threshold:
            run.append(i)
        elif run:
            pos.append(int(np.mean(run)))
            run = []
    if run:
        pos.append(int(np.mean(run)))
    return pos


_RUN = re.compile(r"[A-Za-z]{9,}")


def restore_spaces(text: str) -> str:
    """The bundled OCR model often drops spaces in English ("Revenuegrewto18.4million"). Long letter runs are
    split with a word-frequency model (wordninja) and spaces are put back around numbers and after commas."""
    import wordninja

    text = _RUN.sub(lambda m: " ".join(wordninja.split(m.group(0))) if not m.group(0).isupper() else m.group(0), text)
    text = re.sub(r"(?<=[a-z]{2})(?=\d)|(?<=\d)(?=[a-z]{2})", " ", text)
    text = re.sub(r"(?<=[a-z])([,;])(?=[A-Za-z])", r"\1 ", text)
    text = re.sub(r"^(\d{1,2}(?:\.\d+)*\.)(?=[A-Z][a-z])", r"\1 ", text)
    return re.sub(r"(?<=[a-z]{2})\.(?=[A-Z][a-z])", ". ", text)


def ocr_segments(img: Image.Image, scale: float) -> tuple[list[Seg], list[Table], float | None]:
    """OCR an image; returns segments and tables in page units (pixels / scale) and mean confidence."""
    gray = np.array(img.convert("L"))
    result, _ = _ocr_engine()(gray)
    boxes = []
    for quad, text, conf in result or []:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        boxes.append((min(xs), min(ys), max(xs), max(ys), restore_spaces(text.strip()), float(conf)))
    tables, used = [], set()
    for bbox, ys, xs in _ruled_tables(gray):
        rows = [["" for _ in range(len(xs) - 1)] for _ in range(len(ys) - 1)]
        claimed = set()
        for k, (x0, y0, x1, y1, text, _) in enumerate(boxes):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not _inside(cx, cy, bbox):
                continue
            r = next((i for i in range(len(ys) - 1) if ys[i] <= cy < ys[i + 1]), None)
            c = next((j for j in range(len(xs) - 1) if xs[j] <= cx < xs[j + 1]), None)
            if r is not None and c is not None:
                rows[r][c] = f"{rows[r][c]} {text}".strip()
                claimed.add(k)
        rows = [r for r in rows if any(r)]
        if len(rows) >= 2:  # a grid with one filled row is more likely a box around text; keep that text as text
            tables.append(Table(tuple(v / scale for v in bbox), rows))
            used |= claimed
    segs = [Seg(x0 / scale, y0 / scale, x1 / scale, y1 / scale, text, round((y1 - y0) / scale * 0.8, 1), conf=conf)
            for k, (x0, y0, x1, y1, text, conf) in enumerate(boxes) if k not in used and text]
    confs = [b[5] for b in boxes]
    return segs, tables, (round(float(np.mean(confs)), 3) if confs else None)


# ---------- reading order and blocks ----------

def _gutter(segs: list[Seg], width: float) -> float | None:
    """x of a vertical whitespace channel in the middle third that many lines sit beside but few cross."""
    body = [s for s in segs if s.x1 - s.x0 < width * 0.48]
    if len(body) < 6:
        return None
    best = None
    for x in np.linspace(width * 0.35, width * 0.65, 61):
        crossing = sum(s.x0 < x < s.x1 for s in segs)
        left = sum(s.x1 <= x for s in body)
        right = sum(s.x0 >= x for s in body)
        if crossing <= len(segs) * 0.05 and min(left, right) >= 3:
            score = min(left, right) - 3 * crossing
            if best is None or score > best[0]:
                best = (score, x)
    return best[1] if best else None


def reading_order(items: list, width: float, brk=lambda i: False) -> list:
    """Items (Seg or Table) sorted top-down; in two-column bands, the left column is read before the right."""
    segs = [i for i in items if isinstance(i, Seg)]
    g = _gutter(segs, width)
    top = lambda i: i.top if isinstance(i, Seg) else i.bbox[1]
    if g is None:
        return sorted(items, key=lambda i: (top(i), i.x0 if isinstance(i, Seg) else i.bbox[0]))

    def spans(i):
        x0, x1 = (i.x0, i.x1) if isinstance(i, Seg) else (i.bbox[0], i.bbox[2])
        return x0 < g < x1

    out, band = [], []
    for it in sorted(items, key=top):
        if spans(it):
            out += _flush(band, g, top, brk) + [it]
            band = []
        else:
            band.append(it)
    return out + _flush(band, g, top, brk)


def _flush(band: list, g: float, top, brk) -> list:
    """Left column then right column, but only while both columns run side by side: whatever starts below the
    shorter column (e.g. a narrow heading after a two-column section) is read after both."""
    left = [i for i in band if (i.x1 if isinstance(i, Seg) else i.bbox[2]) <= g]
    right = [i for i in band if i not in left]
    if not left or not right:
        return sorted(band, key=top)
    bottom = lambda i: i.bottom if isinstance(i, Seg) else i.bbox[3]
    left, right = sorted(left, key=top), sorted(right, key=top)
    longer, shorter = (left, right) if max(map(bottom, left)) > max(map(bottom, right)) else (right, left)
    end = max(map(bottom, shorter))
    gaps = [top(b) - bottom(a) for col in (left, right) for a, b in itertools.pairwise(col) if bottom(b) <= end]
    widest = max(gaps, default=0)
    cut = next((b for a, b in itertools.pairwise(longer)
                if top(b) > end and (brk(b) or top(b) - bottom(a) > max(1.3 * widest, bottom(a) - top(a)))), None)
    if cut is None:
        return left + right
    head = [i for i in band if top(i) < top(cut)]
    return _flush(head, g, top, brk) + _flush([i for i in band if top(i) >= top(cut)], g, top, brk)


CAPTION = re.compile(r"^(table|figure|fig\.)\s*\d+[:.]", re.IGNORECASE)
LIST_ITEM = re.compile(r"^([•\-–*]|\(?\d{1,2}[.)])\s+\S")
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s*[A-Z]")


def build_blocks(segs: list[Seg], tables: list[Table], width: float, height: float, first_page: bool,
                 ocr: bool = False) -> list[dict]:
    body_size = statistics.median([s.size for s in segs]) if segs else 10
    blocks: list[dict] = []
    for s in segs:
        if s.bottom < height * MARGIN:
            blocks.append(_block("header", s))
        elif s.top > height * (1 - MARGIN):
            blocks.append(_block("footer", s))
    content = [s for s in segs if height * MARGIN <= s.bottom and s.top <= height * (1 - MARGIN)]
    biggest = max((s.size for s in content), default=0)
    cur: list[Seg] = []
    size_tol = max(1.5, 0.3 * body_size) if ocr else 1.5

    def kind(s: Seg) -> str:
        words = len(s.text.split())
        short = words <= 12 and not s.text.rstrip().endswith((".", ","))
        if first_page and s.size >= biggest and s.size >= body_size * 1.5:
            return "title"
        # OCR sizes come from box heights, which vary with ascenders and descenders, so OCR needs more evidence
        big = (words <= 6 and (s.size >= body_size * 1.25 or (s.size >= body_size * 1.1 and NUMBERED_HEADING.match(s.text)))
               if ocr else s.size >= body_size * 1.15)
        if short and (big or (s.bold and NUMBERED_HEADING.match(s.text))):
            return "heading"
        if CAPTION.match(s.text):
            return "caption"
        return "list" if LIST_ITEM.match(s.text) else "paragraph"

    def flush():
        if cur:
            blocks.append(_block(cur[0]._kind, *cur))  # type: ignore[attr-defined]
            cur.clear()

    for s in content:
        s._kind = kind(s)  # type: ignore[attr-defined]
    brk = lambda i: isinstance(i, Table) or i._kind in ("title", "heading")
    for it in reading_order(content + tables, width, brk):
        if isinstance(it, Table):
            flush()
            blocks.append({"type": "table", "bbox": [round(v, 1) for v in it.bbox], "rows": it.rows,
                           "text": "\n".join(" | ".join(r) for r in it.rows)})
            continue
        k = it._kind
        if k == "list" and cur and not cur[-1].text.rstrip().endswith((".", ":", ";", "!", "?")):
            k = "paragraph"  # a wrapped line that happens to start with "5." continues the sentence
        it._kind = k  # type: ignore[attr-defined]
        if cur:
            prev = cur[-1]
            same_col = abs(it.x0 - cur[0].x0) < body_size * 2 or (prev.x0 <= it.cx <= prev.x1)
            gap = it.top - prev.bottom
            continues = (k == "paragraph" and cur[0]._kind in ("paragraph", "list") and same_col  # type: ignore[attr-defined]
                         and -2 < gap < max(prev.bottom - prev.top, it.size) * 0.9 and abs(it.size - prev.size) < size_tol)
            if not continues:
                flush()
        cur.append(it)
        if k in ("title", "heading", "caption"):
            flush()
    flush()
    return blocks


def _block(kind: str, *segs: Seg) -> dict:
    text = ""
    for s in segs:
        t = s.text.strip()
        text = text[:-1] + t if text.endswith("-") and t[:1].islower() else f"{text} {t}".strip()
    confs = [s.conf for s in segs]
    return {"type": kind, "text": text, "bbox": [round(min(s.x0 for s in segs), 1), round(min(s.top for s in segs), 1),
                                                 round(max(s.x1 for s in segs), 1), round(max(s.bottom for s in segs), 1)],
            "size": segs[0].size, "confidence": round(min(confs), 3) if confs and min(confs) < 1 else None}


# ---------- documents ----------

def render(page_or_img, scale: float) -> Image.Image:
    """Rasterize a PDFium page at `scale`, shrunk if needed so a tiny PDF with huge pages can't exhaust memory."""
    if isinstance(page_or_img, Image.Image):
        return page_or_img
    with PDFIUM:
        w, h = page_or_img.get_size()
        scale = min(scale, (MAX_PIXELS / max(w * h, 1)) ** 0.5)
        return page_or_img.render(scale=scale).to_pil().convert("RGB")


def analyze_pdf(data: bytes, ocr: str = "auto", max_pages: int = 20, on_page=None) -> tuple[list[PageResult], list[Image.Image]]:
    """ocr: auto (only pages without a text layer), always, or never."""
    import pdfplumber
    import pypdfium2 as pdfium

    pages, previews = [], []
    with PDFIUM:
        rendered = pdfium.PdfDocument(data)
    try:
        _analyze_pages(pdfplumber, rendered, data, ocr, max_pages, on_page, pages, previews)
    finally:
        with PDFIUM:
            rendered.close()
    return pages, previews


def _analyze_pages(pdfplumber, rendered, data, ocr, max_pages, on_page, pages, previews) -> None:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        if len(pdf.pages) > max_pages:
            raise ValueError(f"The PDF has {len(pdf.pages)} pages; the limit is {max_pages}")
        for i, page in enumerate(pdf.pages):
            t = time.perf_counter()
            # Viewers and PDFium show only the crop box, so measure and place everything relative to it
            b = page.bbox  # the visible area is the crop box clipped to the media box
            cb = (max(page.cropbox[0], b[0]), max(page.cropbox[1], b[1]), min(page.cropbox[2], b[2]), min(page.cropbox[3], b[3]))
            if cb[2] <= cb[0] or cb[3] <= cb[1]:
                cb = tuple(b)
            ox, oy = cb[0] - b[0], cb[1] - b[1]
            page = page.crop(cb)  # keeps rules that cross the edge (clipped), drops what lies fully outside
            w, h = float(cb[2] - cb[0]), float(cb[3] - cb[1])
            segs, tables = _pdf_segments(page)
            if ox or oy:
                segs = [replace(s, x0=s.x0 - ox, x1=s.x1 - ox, top=s.top - oy, bottom=s.bottom - oy) for s in segs]
                tables = [replace(t, bbox=(t.bbox[0] - ox, t.bbox[1] - oy, t.bbox[2] - ox, t.bbox[3] - oy)) for t in tables]
            chars = sum(len(s.text) for s in segs) + sum(len(c) for tb in tables for r in tb.rows for c in r)
            method, conf = "text layer", None
            with PDFIUM:
                pdfium_page = rendered[i]
            if ocr == "always" or (ocr == "auto" and chars < MIN_TEXT_CHARS):
                img = render(pdfium_page, OCR_SCALE)
                segs, tables, conf = ocr_segments(img, img.width / w)  # the render may be capped below OCR_SCALE
                method = "ocr"
            pr = PageResult(i + 1, w, h, method, build_blocks(segs, tables, w, h, i == 0, method == "ocr"), key_values(segs), conf)
            pr.ms = int((time.perf_counter() - t) * 1000)
            pages.append(pr)
            previews.append(render(pdfium_page, VIEW_SCALE))
            if on_page:
                on_page(i + 1, len(pdf.pages))


def analyze_image(data: bytes, max_side: int = 2400, max_pages: int = 20) -> tuple[list[PageResult], list[Image.Image]]:
    """OCR an image; every frame of a multipage TIFF or DCX fax becomes a page (other formats' frames are animation)."""
    from PIL import ImageSequence

    src = Image.open(io.BytesIO(data))
    n = getattr(src, "n_frames", 1) if src.format in ("TIFF", "DCX") else 1
    if n > max_pages:
        raise ValueError(f"The image has {n} pages; the limit is {max_pages}")
    pages, previews = [], []
    for i, frame in enumerate(itertools.islice(ImageSequence.Iterator(src), n)):
        if frame.size[0] * frame.size[1] > (Image.MAX_IMAGE_PIXELS or MAX_PIXELS):  # Pillow checks only the first frame
            raise ValueError(f"Page {i + 1} is too large ({frame.size[0]}x{frame.size[1]} pixels)")
        img = frame.convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        t = time.perf_counter()
        segs, tables, conf = ocr_segments(img, 1.0)
        w, h = float(img.width), float(img.height)
        pages.append(PageResult(i + 1, w, h, "ocr", build_blocks(segs, tables, w, h, i == 0, True), key_values(segs), conf,
                                int((time.perf_counter() - t) * 1000)))
        previews.append(img)
    return pages, previews


def plain_text(data: bytes) -> str:
    """What a plain pypdf extraction (the knowledge base's default PDF parser) returns."""
    from pypdf import PdfReader

    return "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)


FIELD = re.compile(r"^([A-Z][A-Za-z0-9 ()%/#.-]{1,30}):\s*(\S.{0,60})?$")


def key_values(segs: list[Seg]) -> dict[str, str]:
    """'Label: value' pairs, e.g. invoice fields, from single lines or a label with its value further right."""
    out: dict[str, str] = {}
    for line in _group_lines(segs, key=lambda s: s.top, tol=3):
        line.sort(key=lambda s: s.x0)
        for i, s in enumerate(line):
            if not (m := FIELD.match(s.text.strip())):
                continue
            value = m.group(2) or (line[i + 1].text.strip() if i + 1 < len(line) and not FIELD.match(line[i + 1].text) else "")
            if value:
                out.setdefault(m.group(1).strip(), value.strip())
    return out


def _md_table(rows: list[list[str]]) -> str:
    n = max(map(len, rows))
    rows = [[c.replace("|", "\\|").replace("\n", " ") for c in r] + [""] * (n - len(r)) for r in rows]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * n] + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def to_markdown(pages: list[PageResult]) -> str:
    parts = []
    for p in pages:
        for b in p.blocks:
            t = b["type"]
            if t in ("header", "footer"):
                continue
            parts.append({"title": f"# {b['text']}", "heading": f"## {b['text']}", "caption": f"*{b['text']}*",
                          "list": f"- {LIST_ITEM.sub(lambda m: m.group(0)[len(m.group(1)):].lstrip(), b['text'])}",
                          "table": _md_table(b["rows"]) if t == "table" else ""}.get(t, b["text"]))
    return "\n\n".join(parts)
