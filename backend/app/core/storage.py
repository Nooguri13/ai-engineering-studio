"""Usage/event storage. MongoDB when MONGODB_URI is set, otherwise local SQLite."""
import json
import sqlite3
import threading
import time
from typing import Any

from app.config import get_settings
from app.core.auth import user_scope


class SQLiteStore:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, collection TEXT, ts REAL, doc TEXT)"
        )
        self.conn.commit()

    def insert(self, collection: str, doc: dict[str, Any]) -> None:
        doc = _stamp(doc)
        with self._lock:
            self.conn.execute(
                "INSERT INTO events (collection, ts, doc) VALUES (?, ?, ?)",
                (collection, doc["ts"], json.dumps(doc)),
            )
            self.conn.commit()

    def find(self, collection: str, limit: int = 1000) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                f"SELECT doc FROM events WHERE collection=?{self._user_sql()} ORDER BY ts DESC LIMIT ?",
                (collection, *self._user_arg(), limit),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def count(self, collection: str, since: float = 0, exclude_feature: str | None = None) -> int:
        skip = " AND json_extract(doc, '$.feature') IS NOT ?" if exclude_feature else ""
        with self._lock:
            return self.conn.execute(
                f"SELECT COUNT(*) FROM events WHERE collection=? AND ts>=?{skip}{self._user_sql()}",
                (collection, since, *((exclude_feature,) if exclude_feature else ()), *self._user_arg()),
            ).fetchone()[0]

    def clear(self, collection: str) -> None:
        with self._lock:
            self.conn.execute(f"DELETE FROM events WHERE collection=?{self._user_sql()}",
                              (collection, *self._user_arg()))
            self.conn.commit()

    @staticmethod
    def _user_sql() -> str:
        return " AND json_extract(doc, '$.owner_id') = ?" if user_scope() else ""

    @staticmethod
    def _user_arg() -> tuple:
        uid = user_scope()
        return (uid,) if uid else ()


class MongoStore:
    def __init__(self, uri: str, db: str):
        from pymongo import MongoClient

        self.db = MongoClient(uri, serverSelectionTimeoutMS=3000)[db]

    def insert(self, collection: str, doc: dict[str, Any]) -> None:
        self.db[collection].insert_one(_stamp(doc))

    def find(self, collection: str, limit: int = 1000) -> list[dict[str, Any]]:
        cur = self.db[collection].find(_user_filter(), {"_id": 0}).sort("ts", -1).limit(limit)
        return list(cur)

    def count(self, collection: str, since: float = 0, exclude_feature: str | None = None) -> int:
        skip = {"feature": {"$ne": exclude_feature}} if exclude_feature else {}
        return self.db[collection].count_documents({**_user_filter(), **skip, "ts": {"$gte": since}})

    def clear(self, collection: str) -> None:
        self.db[collection].delete_many(_user_filter())


def _stamp(doc: dict[str, Any]) -> dict[str, Any]:
    uid = user_scope()
    return {"ts": time.time(), **doc, **({"owner_id": uid} if uid else {})}


def _user_filter() -> dict[str, str]:
    uid = user_scope()
    return {"owner_id": uid} if uid else {}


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
