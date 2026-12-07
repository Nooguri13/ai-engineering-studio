"""One SQLite file for the LLMOps tables (prompt versions, traces, cache)."""
import sqlite3
import threading

from app.config import get_settings

_lock = threading.RLock()
_con: sqlite3.Connection | None = None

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
    global _con
    with _lock:
        if _con is None:
            _con = sqlite3.connect(get_settings().data_dir / "llmops.db", check_same_thread=False)
            _con.row_factory = sqlite3.Row
            _con.executescript(SCHEMA)
        return _con


def query(sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    with _lock:
        return con().execute(sql, args).fetchall()


def execute(sql: str, args: tuple = ()) -> int:
    with _lock:
        cur = con().execute(sql, args)
        con().commit()
        return cur.lastrowid or cur.rowcount
