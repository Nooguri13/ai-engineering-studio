"""Builds the Document AI sample files and their ground truth (run once; the outputs are committed).

- northwind_q3_report.pdf: two-column report whose text is drawn line by line *across* both columns
  (as many PDF producers do), with ruled tables and a running header/footer.
- northwind_q3_scanned.pdf: the same pages rasterised, slightly rotated and noisy, with no text layer.
- invoice_2041.pdf: one-page invoice with key/value fields and a line-item table.
"""
import json
import random
import textwrap
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parents[1] / "sample_data" / "docai"
W, H = letter
M = 54
GUTTER = 24
COL_W = (W - 2 * M - GUTTER) / 2
BODY, LEAD = 10, 13.5

REPORT = [
    ("title", "Northwind Analytics Q3 2026 Quarterly Report"),
    ("h", "1. Executive summary"),
    ("cols", [
        ("Revenue grew to 18.4 million dollars in the third quarter, up 12 percent from the second quarter. "
        "Growth came mainly from the European market, where two large retail customers moved their forecasting "
        "workloads onto the platform after a six month pilot."),
        ("Operating costs rose more slowly than revenue. Cloud spending per customer fell by 9 percent after the "
        "migration to spot instances, and support headcount stayed flat while ticket volume grew."),
        ("The company closed the quarter with 412 paying customers and a net revenue retention rate of 118 percent. "
        "Churn was concentrated among small accounts on the monthly plan."),
        ("Management expects the fourth quarter to be the strongest of the year, driven by seasonal retail demand "
        "and the general release of the anomaly detection module in October."),
    ]),
    ("h", "2. Revenue by region"),
    ("caption", "Table 1: Revenue by region in millions of dollars"),
    ("table", [["Region", "Q1", "Q2", "Q3", "Growth"],
               ["North America", "7.2", "7.6", "8.1", "6.6%"],
               ["Europe", "3.9", "4.4", "5.6", "27.3%"],
               ["Asia Pacific", "2.8", "3.1", "3.4", "9.7%"],
               ["Latin America", "1.1", "1.3", "1.3", "0.0%"],
               ["Total", "15.0", "16.4", "18.4", "12.2%"]]),
    ("page",),
    ("h", "3. Customer metrics"),
    ("cols", [
        ("Average contract value increased to 44,700 dollars as more customers bought the annual plan with priority "
        "support. Enterprise customers now account for 61 percent of revenue."),
        ("Time to first value, measured from signup to the first published dashboard, dropped from eleven days to "
        "six days after the new onboarding checklist launched in July."),
        ("Support satisfaction stayed above target at 4.6 out of 5. The median first response time was 38 minutes "
        "across all plans."),
        ("The free trial converted at 14 percent, slightly below the 15 percent goal, mainly because of slower "
        "sales follow-up in August."),
    ]),
    ("caption", "Table 2: Key customer metrics"),
    ("table", [["Metric", "Q2", "Q3"],
               ["Paying customers", "371", "412"],
               ["Net revenue retention", "114%", "118%"],
               ["Monthly churn", "1.9%", "1.6%"],
               ["Support satisfaction", "4.5", "4.6"]]),
    ("h", "4. Outlook"),
    ("cols", [
        ("For the fourth quarter the company forecasts revenue between 20.5 and 21.5 million dollars. Hiring will "
        "focus on solutions engineers in Europe to support the growing pipeline."),
        ("The main risks are longer procurement cycles at large retailers and rising GPU prices, which could raise "
        "the cost of the forecasting service."),
    ]),
]

INVOICE_FIELDS = [("Invoice number", "INV-2041"), ("Invoice date", "2026-10-03"), ("Due date", "2026-11-02"),
                  ("Customer", "Contoso Retail Ltd"), ("PO number", "PO-77815")]
INVOICE_TABLE = [["Item", "Qty", "Unit price", "Amount"],
                 ["Forecasting platform, annual plan", "1", "36,000.00", "36,000.00"],
                 ["Priority support", "1", "6,000.00", "6,000.00"],
                 ["Onboarding workshop (days)", "3", "1,500.00", "4,500.00"],
                 ["Additional seats", "12", "180.00", "2,160.00"]]
INVOICE_TOTALS = [("Subtotal", "48,660.00"), ("Tax (8%)", "3,892.80"), ("Total due", "52,552.80")]


def wrap(text: str, width: float, font="Helvetica", size=BODY) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        nxt = f"{cur} {w}".strip()
        if stringWidth(nxt, font, size) <= width:
            cur = nxt
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def draw_table(c: canvas.Canvas, rows: list[list[str]], y: float, widths: list[float]) -> float:
    rh = 18
    x0 = M
    for i, row in enumerate(rows):
        x = x0
        for j, cell in enumerate(row):
            c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 9.5)
            if j == 0:
                c.drawString(x + 5, y - 12.5, cell)
            else:
                c.drawRightString(x + widths[j] - 5, y - 12.5, cell)
            x += widths[j]
        y -= rh
    total_w = sum(widths)
    c.setLineWidth(0.6)
    for i in range(len(rows) + 1):
        c.line(x0, y + rh * (len(rows) - i), x0 + total_w, y + rh * (len(rows) - i))
    x = x0
    for wdt in [0, *widths]:
        x += wdt
        c.line(x, y, x, y + rh * len(rows))
    return y - 14


def header_footer(c: canvas.Canvas, page: int, pages: int, title: str):
    c.setFont("Helvetica", 8)
    c.setFillGray(0.35)
    c.drawString(M, H - 30, title)
    c.drawRightString(W - M, H - 30, "Confidential")
    c.drawCentredString(W / 2, 26, f"Page {page} of {pages}")
    c.setFillGray(0)


def build_report(path: Path) -> dict:
    truth = {"headings": [], "paragraphs": [], "tables": [], "title": ""}
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setTitle("Northwind Analytics Q3 2026 Quarterly Report")
    pages = sum(1 for b in REPORT if b[0] == "page") + 1
    page, y = 1, H - 70
    header_footer(c, page, pages, "Northwind Analytics | Q3 2026")
    for block in REPORT:
        kind = block[0]
        if kind == "page":
            c.showPage()
            page += 1
            y = H - 70
            header_footer(c, page, pages, "Northwind Analytics | Q3 2026")
        elif kind == "title":
            c.setFont("Helvetica-Bold", 20)
            c.drawString(M, y - 20, block[1])
            truth["title"] = block[1]
            y -= 46
        elif kind == "h":
            c.setFont("Helvetica-Bold", 13)
            c.drawString(M, y - 13, block[1])
            truth["headings"].append(block[1])
            y -= 26
        elif kind == "caption":
            c.setFont("Helvetica-Oblique", 9)
            c.drawString(M, y - 9, block[1])
            truth["paragraphs"].append(block[1])
            y -= 16
        elif kind == "table":
            rows = block[1]
            widths = [170] + [70] * (len(rows[0]) - 1)
            y = draw_table(c, rows, y, widths)
            truth["tables"].append(rows)
        elif kind == "cols":
            paras = block[1]
            half = (len(paras) + 1) // 2
            cols = [paras[:half], paras[half:]]
            col_lines = []
            for col in cols:
                lines = []
                for p in col:
                    lines += wrap(p, COL_W) + [""]
                col_lines.append(lines[:-1])
            truth["paragraphs"] += paras
            # Drawn row by row across both columns: the content stream order is not the reading order.
            c.setFont("Helvetica", BODY)
            for i in range(max(map(len, col_lines))):
                for k, lines in enumerate(col_lines):
                    if i < len(lines) and lines[i]:
                        c.drawString(M + k * (COL_W + GUTTER), y - BODY - i * LEAD, lines[i])
            y -= max(map(len, col_lines)) * LEAD + 18
    c.save()
    return truth


def build_invoice(path: Path) -> dict:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setTitle("Invoice INV-2041")
    y = H - 70
    c.setFont("Helvetica-Bold", 22)
    c.drawString(M, y - 22, "Invoice")
    c.setFont("Helvetica", 9.5)
    for i, line in enumerate(["Northwind Analytics Inc.", "200 Harbor Street, Seattle, WA 98101", "billing@northwind.example"]):
        c.drawRightString(W - M, y - 10 - i * 13, line)
    y -= 70
    c.setFont("Helvetica", 10.5)
    for k, v in INVOICE_FIELDS:
        c.drawString(M, y, f"{k}: {v}")
        y -= 16
    y -= 14
    y = draw_table(c, INVOICE_TABLE, y, [250, 50, 90, 90])
    c.setFont("Helvetica", 10.5)
    for k, v in INVOICE_TOTALS:
        c.drawRightString(W - M - 100, y, f"{k}:")
        c.drawRightString(W - M - 34, y, v)
        y -= 16
    y -= 20
    c.setFont("Helvetica", 9.5)
    for line in textwrap.wrap("Payment terms: net 30 days by bank transfer. Please quote the invoice number with your payment.", 100):
        c.drawString(M, y, line)
        y -= 13
    c.save()
    return {"title": "Invoice", "headings": [], "paragraphs": [], "tables": [INVOICE_TABLE],
            "fields": dict(INVOICE_FIELDS + INVOICE_TOTALS)}


def scan(src: Path, dst: Path, seed: int = 7):
    rng = random.Random(seed)
    pdf = pdfium.PdfDocument(str(src))
    images = []
    for page in pdf:
        img = page.render(scale=150 / 72).to_pil().convert("L")
        img = img.rotate(rng.uniform(-0.8, 0.8), resample=Image.BICUBIC, expand=False, fillcolor=255)
        img = img.filter(ImageFilter.GaussianBlur(0.6))
        px = img.load()
        for _ in range(img.width * img.height // 400):
            x, yy = rng.randrange(img.width), rng.randrange(img.height)
            px[x, yy] = rng.choice((90, 160, 200))
        images.append(img)
    buf = BytesIO()
    images[0].save(buf, "PDF", resolution=150, save_all=True, append_images=images[1:])
    dst.write_bytes(buf.getvalue())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    report = build_report(OUT / "northwind_q3_report.pdf")
    scan(OUT / "northwind_q3_report.pdf", OUT / "northwind_q3_scanned.pdf")
    invoice = build_invoice(OUT / "invoice_2041.pdf")
    truth = {"northwind_q3_report.pdf": report, "northwind_q3_scanned.pdf": report, "invoice_2041.pdf": invoice}
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)
