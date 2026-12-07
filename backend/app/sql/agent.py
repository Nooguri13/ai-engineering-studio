"""Text-to-SQL agent: schema-grounded LLM generation with execution feedback (self-correction), a rule-based
semantic layer as the no-LLM fallback, automatic chart selection and a natural-language summary of the result."""
from __future__ import annotations

import re

from app.providers.llm import chat
from app.sql import db

SQL_PROMPT = """You are an expert SQLite analyst. Write ONE SQLite SELECT query that answers the question.

{schema}

Rules: only SELECT (or WITH ... SELECT); use the exact table and column names above; give computed columns short
snake_case aliases; round money to 2 decimals; order results meaningfully; LIMIT 50 unless asked for everything.
Reply with only the SQL inside a ```sql code block.

Example question: Revenue by country in 2025
```sql
SELECT c.country, ROUND(SUM(i.quantity * i.unit_price), 2) AS revenue
FROM orders o JOIN order_items i ON i.order_id = o.id JOIN customers c ON c.id = o.customer_id
WHERE o.status = 'completed' AND strftime('%Y', o.order_date) = '2025'
GROUP BY c.country ORDER BY revenue DESC;
```

Question: {question}"""
FIX_PROMPT = """That query failed or returned nothing useful.

Query:
```sql
{sql}
```
Problem: {error}

Write a corrected query. Reply with only the SQL inside a ```sql code block."""
SUMMARY_PROMPT = ("Question: {question}\nSQL result (columns {columns}, first rows):\n{rows}\n\n"
                  "Answer the question in 1-2 sentences using the numbers above. Do not mention SQL.")

REVENUE = "ROUND(SUM(i.quantity * i.unit_price), 2)"
METRICS = [  # (keywords, alias, expression); first match wins, so specific phrases come first
    (("average order value", "aov", "avg order value"), "avg_order_value", f"ROUND(SUM(i.quantity * i.unit_price) / COUNT(DISTINCT o.id), 2)"),
    (("units", "quantity", "items sold"), "units_sold", "SUM(i.quantity)"),
    (("how many customers", "number of customers", "customers count", "customer count", "count customers"), "customers", "COUNT(DISTINCT c.id)"),
    (("how many orders", "number of orders", "order count", "total orders"), "orders", "COUNT(DISTINCT o.id)"),
    (("revenue", "sales", "sold", "earn", "earned", "earnings", "income", "money"), "revenue", REVENUE),
    (("orders",), "orders", "COUNT(DISTINCT o.id)"),
]
UNSUPPORTED = r"\b(refund\w*|shares?|rates?|ratios?|percent\w*|never|without)\b|%"
DIMENSIONS = [
    (("by month", "per month", "monthly", "each month", "trend", "over time"), "month", "strftime('%Y-%m', o.order_date)"),
    (("by year", "per year", "yearly", "each year"), "year", "strftime('%Y', o.order_date)"),
    (("category", "categories"), "category", "p.category"),
    (("product",), "product", "p.name"),
    (("country", "countries"), "country", "c.country"),
    (("segment",), "segment", "c.segment"),
    (("customer", "buyers", "spenders"), "customer", "c.name"),
    (("status",), "status", "o.status"),
]
FROM = ("FROM orders o JOIN order_items i ON i.order_id = o.id JOIN products p ON p.id = i.product_id "
        "JOIN customers c ON c.id = o.customer_id")


def is_llm(model: str | None) -> bool:
    return bool(model) and not model.startswith("echo:")


def rule_based_sql(question: str) -> str:
    """A tiny semantic layer: map metric + dimension + filters in the question onto a governed SQL template."""
    q = question.lower()
    metric = next(((a, e) for kws, a, e in METRICS if any(re.search(rf"\b{re.escape(k)}\b", q) for k in kws)), None)
    dims = [(a, e) for kws, a, e in DIMENSIONS if any(re.search(rf"\b{k}", q) for k in kws)]
    order_ctx = re.search(r"\b(orders?|payments?|purchases?|transactions?|status|revenue|sales)\b", q)
    neg = r"\b(?:excluding|except|without|not|non-?|other than|ignoring)\s+(?:any\s+|the\s+)?" \
          r"(?:refunded|cancelled|completed)\b(?:\s+(?:or|and|nor)\s+(?:refunded|cancelled|completed)\b)*"
    excluded = sorted({st for m in re.finditer(neg, q) for st in re.findall(r"refunded|cancelled|completed", m.group(0))})
    if re.search(neg + r"\s*,\s*(?:refunded|cancelled|completed)\b", q):
        raise ValueError("It's ambiguous whether the status after the comma is also excluded. Use 'or' to exclude "
                         "several statuses, or pick an LLM.")
    if excluded and metric and metric[0] == "customers":
        raise ValueError("Counting customers without a status is an anti-join the rule-based parser doesn't support. "
                         "Pick an LLM.")
    named = re.sub(neg, " ", q)
    status = next((st for st in ("refunded", "cancelled", "completed") if re.search(rf"\b{st}\b", named)), None)
    if (status or excluded) and not order_ctx and status != "refunded":
        raise ValueError(f"'{status or excluded[0]}' isn't clearly about an order's status. Rephrase with 'orders' or "
                         "pick an LLM.")
    if status and re.search(r"\b(by|per|each)\s+status", q):
        status = None
    elif status:
        dims = [d for d in dims if d[0] != "status"]
    blocked = [m.group(0) for m in re.finditer(UNSUPPORTED, named)]  # an excluded status is a filter, not a topic
    if status or any(d[0] == "status" for d in dims):
        blocked = [w for w in blocked if not w.startswith("refund")]
    if metric is None or blocked:
        raise ValueError("The rule-based parser only understands totals of revenue, orders, customers, units and "
                         "average order value (no rates, shares or anti-joins). Pick an LLM to ask anything else.")
    if metric[0] == "customers":
        dims = [d for d in dims if d[0] != "customer"]
        if not status and not excluded and all(d[0] in ("country", "segment") for d in dims) and not re.search(r"\b(20\d\d|order\w*|bought|buy\w*|purchas\w*|spent)\b", q) \
                and not any(cat.lower() in q for cat in db.PRODUCTS):
            return _customers_only(q, dims)
    if status:
        where = [f"o.status = '{status}'"]
    elif excluded:
        where = ["o.status NOT IN (" + ", ".join(f"'{st}'" for st in excluded) + ")"]
    else:
        where = [] if any(d[0] == "status" for d in dims) else ["o.status = 'completed'"]
    if m := re.search(r"\b(20\d\d)\b", q):
        where.append(f"strftime('%Y', o.order_date) = '{m.group(1)}'")
    for cat in db.PRODUCTS:
        if cat.lower() in q and (not dims or dims[0][0] != "category"):
            where.append(f"p.category = '{cat}'")
    for country, _ in db.COUNTRIES:
        if country.lower() in q:
            where.append(f"c.country = '{country}'")
    where_sql = f" WHERE {' AND '.join(where)}" if where else ""
    if not dims:
        return f"SELECT {metric[1]} AS {metric[0]} {FROM}{where_sql}"
    dim = dims[0]
    timeline = dim[0] in ("month", "year")
    limit, bottom = _rank(q)
    order = "1" if timeline and not limit else f"2 {'ASC' if bottom else 'DESC'}"
    group = "c.id" if dim[0] == "customer" else "1"  # names aren't unique
    return (f"SELECT {dim[1]} AS {dim[0]}, {metric[1]} AS {metric[0]} {FROM}{where_sql} "
            f"GROUP BY {group} ORDER BY {order}" + (f" LIMIT {min(limit, 100)}" if limit else ""))


def _rank(q: str) -> tuple[int | None, bool]:
    top = re.search(r"\b(?:top|best|biggest|largest)(?:\s+(\d+))?\b", q)
    bottom = re.search(r"\b(?:bottom|worst|lowest)(?:\s+(\d+))?\b", q)
    m = top or bottom
    return (int(m.group(1) or 10) if m else None), bool(bottom)


def _customers_only(q: str, dims: list[tuple[str, str]]) -> str:
    """Customer counts come from the customers table, so people without orders are counted too."""
    where = [f"c.country = '{c}'" for c, _ in db.COUNTRIES if c.lower() in q]
    where_sql = f" WHERE {' AND '.join(where)}" if where else ""
    if not dims:
        return f"SELECT COUNT(*) AS customers FROM customers c{where_sql}"
    limit, bottom = _rank(q)
    return (f"SELECT {dims[0][1]} AS {dims[0][0]}, COUNT(*) AS customers FROM customers c{where_sql} "
            f"GROUP BY 1 ORDER BY 2 {'ASC' if bottom else 'DESC'}" + (f" LIMIT {min(limit, 100)}" if limit else ""))


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    sql = (m.group(1) if m else text).strip()
    m = re.search(r"\b(with|select)\b", sql, re.I)
    return sql[m.start():].strip() if m else sql


def chart_spec(columns: list[str], rows: list[list]) -> dict:
    """Pick a visualization from the result's shape, like a BI tool's 'auto' chart."""
    if not rows or not columns:
        return {"type": "empty"}
    if len(rows) == 1 and len(columns) == 1:
        return {"type": "kpi", "value": columns[0]}
    numeric = [i for i in range(len(columns)) if all(isinstance(r[i], (int, float)) or r[i] is None for r in rows)]
    labels = [i for i in range(len(columns)) if i not in numeric]
    if not numeric or not labels:
        return {"type": "table"}
    x = labels[0]
    is_time = all(isinstance(r[x], str) and re.fullmatch(r"\d{4}(-\d{2}){0,2}", r[x]) for r in rows)
    in_order = all(rows[i][x] <= rows[i + 1][x] for i in range(len(rows) - 1)) if is_time else False
    kind = "line" if in_order and len(rows) > 2 else "bar"  # ranked periods aren't a timeline
    return {"type": kind, "x": columns[x], "y": [columns[i] for i in numeric]}


def summarize(question: str, res: dict, model: str | None) -> tuple[str, float]:
    cols, rows = res["columns"], res["rows"]
    if not rows:
        return "The query returned no rows.", 0.0
    if is_llm(model):
        r = chat([{"role": "user", "content": SUMMARY_PROMPT.format(question=question, columns=cols, rows=rows[:15])}],
                 model, temperature=0.1, max_tokens=120, feature="text_to_sql")
        return r.text, r.cost_usd
    if len(rows) == 1:
        return "; ".join(f"{c}: {v}" for c, v in zip(cols, rows[0])), 0.0
    return f"{len(rows)} rows. First: " + ", ".join(f"{c} = {v}" for c, v in zip(cols, rows[0])), 0.0


def ask(question: str, model: str | None, max_attempts: int = 3, summary: bool = True) -> dict:
    attempts: list[dict] = []
    cost = 0.0
    sql, res = "", None
    if not is_llm(model):
        sql = rule_based_sql(question)
        res = db.run_sql(sql)
        attempts.append({"method": "rules", "sql": sql, "ok": True, "ms": res["ms"]})
    else:
        messages = [{"role": "user", "content": SQL_PROMPT.format(schema=db.schema_prompt(), question=question)}]
        for n in range(max_attempts):
            try:
                r = chat(messages, model, temperature=0.0, max_tokens=400, feature="text_to_sql")
            except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                raise ValueError(f"LLM call failed: {e}") from e
            cost += r.cost_usd
            sql = extract_sql(r.text)
            try:
                res = db.run_sql(sql)
                error = None if res["rows"] else "The query returned no rows; check filters and value spellings."
            except ValueError as e:
                res, error = None, str(e)
            attempts.append({"method": "llm", "attempt": n + 1, "sql": sql, "ok": error is None, "error": error,
                             "latency_ms": r.latency_ms})
            if error is None or (res is not None and n == max_attempts - 1):
                break
            messages += [{"role": "assistant", "content": r.text},
                         {"role": "user", "content": FIX_PROMPT.format(sql=sql, error=error)}]
        if res is None:
            raise ValueError(f"No working SQL after {max_attempts} attempts. Last error: {attempts[-1]['error']}")
    text, c = summarize(question, res, model) if summary else ("", 0.0)
    return {"question": question, "sql": sql, **res, "chart": chart_spec(res["columns"], res["rows"]),
            "summary": text, "attempts": attempts, "cost_usd": round(cost + c, 6)}


def _decimals(v: float) -> int:
    r = repr(float(v))
    return len(r.split(".")[1].rstrip("0")) if "." in r and "e" not in r else 6


def _same_value(x, y) -> bool:
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) <= 0.5 * 10 ** -min(_decimals(x), _decimals(y)) + 1e-9  # compare at the coarser precision
    return x == y


def same_result(a: dict, b: dict) -> bool:
    """Execution accuracy: order-insensitive, column names ignored, floats compared at the coarser of the two precisions."""
    key = lambda r: repr(tuple(round(v) if isinstance(v, float) else v for v in r))  # noqa: E731
    ra, rb = sorted(a["rows"], key=key), sorted(b["rows"], key=key)
    return len(ra) == len(rb) and all(len(x) == len(y) and all(map(_same_value, x, y)) for x, y in zip(ra, rb))
