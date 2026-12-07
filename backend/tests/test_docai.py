import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.docai import layout, service
from app.main import app

client = TestClient(app)
TRUTH = json.loads((service.SAMPLES / "truth.json").read_text())


def _md(name: str) -> tuple[list, str]:
    pages, _ = layout.analyze_pdf((service.SAMPLES / name).read_bytes())
    return pages, layout.to_markdown(pages)


def test_digital_report_layout_beats_plain_text():
    name = "northwind_q3_report.pdf"
    pages, md = _md(name)
    t = TRUTH[name]
    assert md.startswith(f"# {t['title']}") and all(f"## {h}" in md for h in t["headings"])
    blocks = [b for p in pages for b in p.blocks]
    assert not any(b["type"] in ("header", "footer") and b["text"] in md for b in blocks)
    text = " ".join(b["text"] for b in blocks if b["type"] in ("paragraph", "title", "heading", "list"))
    body = service._words(" ".join([t["title"], *t["headings"], *t["paragraphs"]]))
    layout_score = service.ordered_recall(body, service._words(text))
    plain_score = service.ordered_recall(body, service._words(layout.plain_text((service.SAMPLES / name).read_bytes())))
    assert layout_score > 0.9 and plain_score < 0.8  # two columns interleave in plain extraction
    tables = [b["rows"] for b in blocks if b["type"] == "table"]
    assert service.table_accuracy(t["tables"], tables) == 1.0


def test_scanned_report_uses_ocr():
    name = "northwind_q3_scanned.pdf"
    pages, md = _md(name)
    assert all(p.method == "ocr" and p.ocr_confidence > 0.9 for p in pages)
    assert layout.plain_text((service.SAMPLES / name).read_bytes()).strip() == ""
    assert "Revenue grew to 18.4 million dollars" in md  # spaces restored in OCR output
    tables = [b["rows"] for p in pages for b in p.blocks if b["type"] == "table"]
    assert service.table_accuracy(TRUTH[name]["tables"], tables) > 0.9


def test_invoice_fields_and_items():
    pages, md = _md("invoice_2041.pdf")
    t = TRUTH["invoice_2041.pdf"]
    assert pages[0].fields == t["fields"]
    assert "| Priority support | 1 | 6,000.00 | 6,000.00 |" in md


def test_helpers():
    assert layout.restore_spaces("Revenuegrewto18.4milliondollars") == "Revenue grew to 18.4 million dollars"
    assert layout.restore_spaces("4.Outlook") == "4. Outlook" and layout.restore_spaces("NASA") == "NASA"
    assert service.ordered_recall(["a", "b", "c"], ["c", "a", "b"]) == 2 / 3


def test_api_samples_kb_and_errors():
    assert len(client.get("/api/docai/samples").json()["samples"]) == 3
    r = client.post("/api/docai/samples/invoice_2041.pdf")
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["fields"]["Total due"] == "52,552.80" and doc["stats"]["tables"] == 1
    assert client.get(f"/api/docai/docs/{doc['id']}/pages/1.png").headers["content-type"] == "image/png"
    assert any(d["id"] == doc["id"] for d in client.get("/api/docai/docs").json()["docs"])
    chunks = service.kb_chunks(doc)
    assert any(m["kind"] == "table" and "Priority support" in c for c, m in chunks)
    kb = client.post(f"/api/docai/docs/{doc['id']}/kb")
    assert kb.status_code == 200, kb.text
    assert client.post(f"/api/docai/docs/{doc['id']}/kb").status_code == 409
    client.delete(f"/api/rag/documents/{kb.json()['doc_id']}")
    assert client.get(f"/api/docai/docs/{doc['id']}").json()["kb_doc_id"] is None  # can be added again
    assert client.delete(f"/api/docai/docs/{doc['id']}").json() == {"ok": True}
    assert client.get(f"/api/docai/docs/{doc['id']}").status_code == 404
    assert client.get("/api/docai/docs/../../etc").status_code == 404
    assert client.post("/api/docai/samples/nope.pdf").status_code == 404
    bad = client.post("/api/docai/analyze", files={"file": ("x.pdf", b"%PDF-1.4 broken", "application/pdf")})
    assert bad.status_code == 400
    img = io.BytesIO()
    Image.new("RGB", (400, 120), "white").save(img, "PNG")
    r = client.post("/api/docai/analyze", files={"file": ("blank.png", img.getvalue(), "image/png")})
    assert r.status_code == 200 and r.json()["kind"] == "image"
    client.delete(f"/api/docai/docs/{r.json()['id']}")


def test_page_limit():
    data = (service.SAMPLES / "northwind_q3_report.pdf").read_bytes()
    try:
        layout.analyze_pdf(data, max_pages=1)
    except ValueError as e:
        assert "limit is 1" in str(e)
    else:
        raise AssertionError("page limit not enforced")
