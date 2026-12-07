"""Prompt registry: immutable numbered versions, movable labels (production/staging), diffs and safe rendering."""
import difflib
import string
import threading
import time

from app.llmops import db

_lock = threading.RLock()  # version numbering and seeding are read-then-write

SEED = {
    "support-answer": [
        ("Context:\n{context}\n\nQuestion: {question}\nAnswer:", "baseline: bare context + question"),
        ("You are a concise support agent for the AI Engineering Studio. Answer in at most 2 sentences using only "
         "the context. If the context does not contain the answer, say \"I don't know\".\n\n"
         "Context:\n{context}\n\nQuestion: {question}\nAnswer:", "v2: role, length limit, refusal rule"),
    ],
}


def variables(template: str) -> list[str]:
    names = []
    for _, field, spec, conv in string.Formatter().parse(template):
        if field is None:
            continue
        if spec or conv:
            raise ValueError(f"Placeholder {{{field}}} can't use format specs or conversions.")
        if not field.isidentifier():
            raise ValueError(f"Invalid placeholder {{{field}}}: use simple names like {{question}}.")
        if field not in names:
            names.append(field)
    return names


def render(template: str, values: dict[str, str]) -> str:
    missing = [v for v in variables(template) if v not in values]
    if missing:
        raise ValueError(f"Missing variables: {', '.join(missing)}")
    return template.format(**{k: str(v) for k, v in values.items()})


def create_version(name: str, template: str, model: str | None = None, temperature: float = 0.2, note: str = "") -> dict:
    variables(template)
    with _lock:
        rows = db.query("SELECT MAX(version) AS v FROM prompt_versions WHERE name = ?", (name,))
        version = (rows[0]["v"] or 0) + 1
        db.execute("INSERT INTO prompt_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (name, version, template, model, temperature, note, time.time()))
        if version == 1:
            set_label(name, "production", 1)
    return get_version(name, version)


def ensure_seed() -> None:
    with _lock:
        for name, versions in SEED.items():
            if not db.query("SELECT 1 FROM prompt_versions WHERE name = ?", (name,)):
                for template, note in versions:
                    create_version(name, template, note=note)
                set_label(name, "staging", len(versions))


def _version(r) -> dict:
    return {"name": r["name"], "version": r["version"], "template": r["template"], "model": r["model"],
            "temperature": r["temperature"], "note": r["note"], "created": r["created"],
            "variables": variables(r["template"])}


def get_version(name: str, version: int | None = None, label: str | None = None) -> dict:
    if version is None:
        rows = db.query("SELECT version FROM prompt_labels WHERE name = ? AND label = ?", (name, label or "production"))
        if not rows:
            raise LookupError(f"Prompt '{name}' has no '{label or 'production'}' label.")
        version = rows[0]["version"]
    rows = db.query("SELECT * FROM prompt_versions WHERE name = ? AND version = ?", (name, version))
    if not rows:
        raise LookupError(f"Prompt '{name}' v{version} not found.")
    return _version(rows[0])


def set_label(name: str, label: str, version: int) -> None:
    get_version(name, version)
    db.execute("INSERT OR REPLACE INTO prompt_labels VALUES (?, ?, ?)", (name, label, version))


def list_prompts() -> list[dict]:
    ensure_seed()
    out = {}
    for r in db.query("SELECT * FROM prompt_versions ORDER BY name, version"):
        out.setdefault(r["name"], {"name": r["name"], "versions": [], "labels": {}})["versions"].append(_version(r))
    for r in db.query("SELECT * FROM prompt_labels"):
        if r["name"] in out:
            out[r["name"]]["labels"][r["label"]] = r["version"]
    return list(out.values())


def diff(name: str, a: int, b: int) -> list[str]:
    va, vb = get_version(name, a), get_version(name, b)
    return list(difflib.unified_diff(va["template"].splitlines(), vb["template"].splitlines(),
                                     f"v{a}", f"v{b}", lineterm=""))
