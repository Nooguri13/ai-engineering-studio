"""Usage/event storage. MongoDB when MONGODB_URI is set, otherwise local SQLite."""
import json
import sqlite3
import threading
import time
from typing import Any

from app.config import get_settings


class SQLiteStore:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, collection TEXT, ts REAL, doc TEXT)"
        )
        self.conn.commit()

    def insert(self, collection: str, doc: dict[str, Any]) -> None:
        doc = {"ts": time.time(), **doc}
        with self._lock:
            self.conn.execute(
                "INSERT INTO events (collection, ts, doc) VALUES (?, ?, ?)",
                (collection, doc["ts"], json.dumps(doc)),
            )
            self.conn.commit()

    def find(self, collection: str, limit: int = 1000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT doc FROM events WHERE collection=? ORDER BY ts DESC LIMIT ?", (collection, limit)
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def clear(self, collection: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM events WHERE collection=?", (collection,))
            self.conn.commit()


class MongoStore:
    def __init__(self, uri: str, db: str):
        from pymongo import MongoClient

        self.db = MongoClient(uri, serverSelectionTimeoutMS=3000)[db]

    def insert(self, collection: str, doc: dict[str, Any]) -> None:
        self.db[collection].insert_one({"ts": time.time(), **doc})

    def find(self, collection: str, limit: int = 1000) -> list[dict[str, Any]]:
        cur = self.db[collection].find({}, {"_id": 0}).sort("ts", -1).limit(limit)
        return list(cur)

    def clear(self, collection: str) -> None:
        self.db[collection].delete_many({})


_store = None


def get_store():
    global _store
    if _store is None:
        s = get_settings()
        if s.mongodb_uri:
            _store = MongoStore(s.mongodb_uri, s.mongodb_db)
        else:
            _store = SQLiteStore(str(s.data_dir / "studio.db"))
    return _store


def storage_backend() -> str:
    return "mongodb" if get_settings().mongodb_uri else "sqlite"


def log_usage(feature: str, model: str, provider: str, input_tokens: int, output_tokens: int,
              cost_usd: float, latency_ms: float, **extra: Any) -> None:
    get_store().insert("usage", {
        "feature": feature, "model": model, "provider": provider,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cost_usd": cost_usd, "latency_ms": round(latency_ms, 1), **extra,
    })
