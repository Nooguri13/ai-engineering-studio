"""One SQLite file for the LLMOps tables (prompt versions, traces, cache)."""
import sqlite3
import threading

from app.core.auth import user_data_dir

_lock = threading.RLock()
_cons: dict[str, sqlite3.Connection] = {}  # one database per user folder

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompt_versions (
  name TEXT, version INTEGER, template TEXT, model TEXT, temperature REAL, note TEXT, created REAL,
  PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS prompt_labels (name TEXT, label TEXT, version INTEGER, PRIMARY KEY (name, label));
CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, name TEXT, started REAL, duration_ms REAL, status TEXT,
  attrs TEXT, spans TEXT);
CREATE TABLE IF NOT EXISTS cache (id INTEGER PRIMARY KEY, key TEXT, model TEXT, prompt TEXT, response TEXT,
  embedding BLOB, cost_usd REAL, latency_ms REAL, created REAL, hits INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS cache_key ON cache (key);
"""


def con() -> sqlite3.Connection:
    path = str(user_data_dir() / "llmops.db")
    with _lock:
        if path not in _cons:
            c = sqlite3.connect(path, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.executescript(SCHEMA)
            _cons[path] = c
        return _cons[path]


def query(sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    with _lock:
        return con().execute(sql, args).fetchall()


def execute(sql: str, args: tuple = ()) -> int:
    with _lock:
        c = con()
        cur = c.execute(sql, args)
        c.commit()
        return cur.lastrowid or cur.rowcount
