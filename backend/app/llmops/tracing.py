"""Minimal OpenTelemetry-style tracer: nested spans with timing, attributes and errors, persisted per trace."""
import contextvars
import json
import time
import uuid
from contextlib import contextmanager

from app.llmops import db

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("span", default=None)


class Trace:
    def __init__(self, name: str, **attrs):
        self.id = uuid.uuid4().hex[:16]
        self.name, self.attrs, self.spans = name, attrs, []
        self.t0 = time.perf_counter()
        self.started = time.time()

    @contextmanager
    def span(self, name: str, **attrs):
        parent = _current.get()
        s = {"id": uuid.uuid4().hex[:8], "parent": parent["id"] if parent else None, "name": name,
             "start_ms": round((time.perf_counter() - self.t0) * 1000, 2), "attrs": attrs, "status": "ok"}
        self.spans.append(s)
        token = _current.set(s)
        try:
            yield s["attrs"]
        except Exception as e:
            s["status"], s["attrs"]["error"] = "error", str(e)
            raise
        finally:
            s["duration_ms"] = round((time.perf_counter() - self.t0) * 1000 - s["start_ms"], 2)
            _current.reset(token)

    def finish(self, status: str = "ok") -> dict:
        out = {"id": self.id, "name": self.name, "started": self.started, "status": status, "attrs": self.attrs,
               "duration_ms": round((time.perf_counter() - self.t0) * 1000, 2), "spans": self.spans}
        db.execute("INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (self.id, self.name, self.started, out["duration_ms"], status, json.dumps(self.attrs),
                    json.dumps(self.spans)))
        db.execute("DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY started DESC LIMIT 500)")
        return out


def _row(r) -> dict:
    return {"id": r["id"], "name": r["name"], "started": r["started"], "duration_ms": r["duration_ms"],
            "status": r["status"], "attrs": json.loads(r["attrs"])}


def list_traces(limit: int = 50) -> list[dict]:
    return [_row(r) for r in db.query("SELECT * FROM traces ORDER BY started DESC LIMIT ?", (limit,))]


def get_trace(trace_id: str) -> dict | None:
    rows = db.query("SELECT * FROM traces WHERE id = ?", (trace_id,))
    return {**_row(rows[0]), "spans": json.loads(rows[0]["spans"])} if rows else None
