"""Sample e-commerce SQLite database plus a read-only, time-limited query sandbox for LLM-written SQL."""
from __future__ import annotations

import random
import sqlite3
import threading
import time
from datetime import date, timedelta

from app.config import get_settings

MAX_ROWS = 500
MAX_VALUE_BYTES = 1_000_000
TIMEOUT_S = 3.0
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL,
                        segment TEXT NOT NULL, signup_date TEXT NOT NULL);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, price REAL NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
                     order_date TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders(id),
                          product_id INTEGER NOT NULL REFERENCES products(id), quantity INTEGER NOT NULL,
                          unit_price REAL NOT NULL);
"""
NOTES = [
    "Dates are ISO text (YYYY-MM-DD); use strftime('%Y-%m', order_date) for months.",
    "orders.status is one of 'completed', 'refunded', 'cancelled'. Revenue counts only completed orders.",
    "Revenue = SUM(order_items.quantity * order_items.unit_price).",
    "customers.segment is 'consumer', 'small business' or 'enterprise'.",
]
PRODUCTS = {
    "Laptops": [("Air 13", 999), ("Pro 15", 1899), ("Studio 16", 2499), ("Chromebook Go", 349)],
    "Phones": [("Pixel Lite", 449), ("Galaxy Max", 1199), ("iPhone Mini", 799), ("Nova 5G", 299)],
    "Audio": [("Buds Pro", 199), ("Studio Headphones", 349), ("Party Speaker", 129), ("Soundbar 500", 499)],
    "Accessories": [("USB-C Hub", 49), ("Wireless Mouse", 29), ("Mechanical Keyboard", 119), ("Laptop Sleeve", 39)],
    "Smart Home": [("Smart Bulb", 19), ("Thermostat", 229), ("Video Doorbell", 179), ("Mesh Wi-Fi", 299)],
    "Wearables": [("Fit Band", 79), ("Smartwatch S", 349), ("Smart Ring", 299), ("Kids Watch", 99)],
}
COUNTRIES = [("United States", 0.35), ("United Kingdom", 0.12), ("Germany", 0.12), ("India", 0.12),
             ("Canada", 0.09), ("Brazil", 0.08), ("Japan", 0.07), ("Australia", 0.05)]
FIRST = "Ava Ben Chloe Dev Ella Finn Grace Hiro Isla Jai Kai Lena Mateo Nia Omar Priya Quinn Ravi Sara Theo".split()
LAST = "Ahmed Brown Chen Diaz Evans Fischer Garcia Hughes Ito Jones Khan Lopez Muller Nair Okafor Patel".split()


def db_path():
    return get_settings().data_dir / "shop.db"


def _seed(path) -> None:
    rng = random.Random(7)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    customers = []
    for cid in range(1, 151):
        country = rng.choices([c for c, _ in COUNTRIES], [w for _, w in COUNTRIES])[0]
        segment = rng.choices(["consumer", "small business", "enterprise"], [0.7, 0.22, 0.08])[0]
        signup = date(2024, 6, 1) + timedelta(days=rng.randrange(700))
        customers.append((cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", country, segment, signup.isoformat()))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)
    products = [(i, n, cat, float(p)) for i, (cat, n, p) in
                enumerate(((c, n, p) for c, items in PRODUCTS.items() for n, p in items), start=1)]
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    orders, items = [], []
    start, end = date(2025, 1, 1), date(2026, 6, 30)
    for oid in range(1, 2001):
        c = rng.choice(customers[:135])  # customers 136-150 never order
        day = start + timedelta(days=rng.randrange((end - start).days + 1))
        if day.isoformat() < c[4]:
            day = date.fromisoformat(c[4])
        orders.append((oid, c[0], day.isoformat(), rng.choices(["completed", "refunded", "cancelled"], [0.86, 0.08, 0.06])[0]))
        for _ in range(rng.choices([1, 2, 3, 4], [0.55, 0.28, 0.12, 0.05])[0]):
            p = rng.choice(products)
            qty = rng.choices([1, 2, 3, 5], [0.8, 0.12, 0.05, 0.03])[0] * (3 if c[3] == "enterprise" else 1)
            discount = 0.9 if c[3] == "enterprise" else 1.0
            items.append((len(items) + 1, oid, p[0], qty, round(p[3] * discount, 2)))
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
    con.commit()
    con.close()


def ensure_db() -> None:
    with _lock:
        path = db_path()
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            _seed(tmp)
            tmp.replace(path)


_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _authorize(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def run_sql(sql: str, max_rows: int = MAX_ROWS) -> dict:
    """Execute one read-only SELECT. Defense in depth: read-only file handle, an authorizer that denies anything
    but reads (no PRAGMA/ATTACH/writes), a single-statement API, a wall-clock limit, a row cap, and memory bounds
    (1 MB max string/blob, so e.g. group_concat(randomblob(...)) fails fast; page cache capped; sorts spill to disk)."""
    ensure_db()
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise ValueError("Empty SQL.")
    con = sqlite3.connect(f"file:{db_path()}?mode=ro", uri=True, check_same_thread=False)
    deadline = time.monotonic() + TIMEOUT_S
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
    con.execute("PRAGMA temp_store = FILE")
    con.execute("PRAGMA cache_size = -8000")  # KiB
    con.set_authorizer(_authorize)
    start = time.perf_counter()
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        columns = [d[0] for d in cur.description or []]
    except sqlite3.OperationalError as e:
        raise ValueError("Query took longer than 3 s and was stopped." if "interrupted" in str(e) else f"SQL error: {e}") from e
    except (sqlite3.DatabaseError, sqlite3.Warning) as e:
        raise ValueError(f"SQL error: {e}") from e
    finally:
        con.close()
    return {"columns": columns, "rows": [list(r) for r in rows[:max_rows]], "truncated": len(rows) > max_rows,
            "ms": round((time.perf_counter() - start) * 1000, 1)}


def _ident(name: str) -> str:
    """Quote an identifier read from sqlite_master (identifiers can't be bound as parameters)."""
    return '"' + name.replace('"', '""') + '"'


def schema() -> list[dict]:
    ensure_db()
    con = sqlite3.connect(f"file:{db_path()}?mode=ro", uri=True)
    try:
        out = []
        for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY rowid"):
            cols = con.execute("SELECT * FROM pragma_table_info(?)", (table,)).fetchall()
            fks = {r[3]: f"{r[2]}.{r[4]}" for r in con.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,))}
            columns = []
            for _, name, typ, *_rest in cols:
                samples = [r[0] for r in con.execute(f"SELECT DISTINCT {_ident(name)} FROM {_ident(table)} LIMIT 4")]
                columns.append({"name": name, "type": typ, "references": fks.get(name), "samples": samples})
            count = con.execute(f"SELECT COUNT(*) FROM {_ident(table)}").fetchone()[0]
            out.append({"table": table, "rows": count, "columns": columns})
        return out
    finally:
        con.close()


def schema_prompt() -> str:
    """Schema as CREATE TABLE statements with sample values: the context an LLM needs to write correct SQL."""
    lines = []
    for t in schema():
        n = len(t["columns"])
        cols = "\n".join(f"  {c['name']} {c['type']}" + (" REFERENCES {}({})".format(*c["references"].split(".")) if c["references"] else "")
                         + ("," if i < n - 1 else "") + f"  -- e.g. {', '.join(map(str, c['samples'][:3]))}"
                         for i, c in enumerate(t["columns"]))
        lines.append(f"CREATE TABLE {t['table']} (  -- {t['rows']} rows\n{cols}\n);")
    return "\n".join(lines) + "\n\nNotes:\n" + "\n".join(f"- {n}" for n in NOTES)
