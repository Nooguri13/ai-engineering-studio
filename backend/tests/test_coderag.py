import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.coderag import ask, chunk, index, repo
from app.main import app

client = TestClient(app)

PY = '''import os

LIMIT = 3


def get_user_by_id(uid):
    """Look a user up."""
    return {"id": uid}


class Cart:
    def add(self, item):
        return item
''' + "\n".join(f"    def m{i}(self):\n        return {i}\n" for i in range(40))

TS = "import x from 'y'\n\nexport function useCart() {\n  return 1\n}\n\nexport const priceOf = (p) => p.price\n"


def _zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p, t in files.items():
            z.writestr(f"acme-shop-abc123/{p}", t)
    return buf.getvalue()


def test_python_chunks_follow_structure():
    cs = chunk.chunk_file("shop/cart.py", PY)
    syms = {c["symbol"]: c for c in cs}
    assert syms["get_user_by_id"]["start"] == 6 and syms["get_user_by_id"]["kind"] == "function"
    assert "Cart.add" in syms and "Cart.m39" in syms and syms["Cart"]["kind"] == "class"  # big class split by method
    assert any(c["kind"] == "module" and "LIMIT = 3" in c["text"] for c in cs)
    assert chunk.chunk_file("bad.py", "def (:\n" * 5)[0]["kind"] == "block"  # syntax error -> windows


def test_ts_chunks_and_code_tokens():
    syms = [c["symbol"] for c in chunk.chunk_file("web/cart.ts", TS)]
    assert syms == ["", "useCart", "priceOf"]
    assert chunk.code_tokens("getUserById snake_case_name") == ["getuserbyid", "get", "user", "by", "id", "snake_case_name", "snake", "case", "name"]
    assert chunk.language("Dockerfile") == "config" and chunk.language("x.png") is None


def test_url_parsing_and_zip_filtering():
    assert repo.parse_url("https://github.com/acme/shop") == ("acme", "shop", None)
    assert repo.parse_url("github.com/acme/shop.git") == ("acme", "shop", None)
    assert repo.parse_url("https://github.com/acme/shop/tree/dev") == ("acme", "shop", "dev")
    for bad in ("https://gitlab.com/a/b", "https://github.com/a", "https://github.com/a/b/../../x", "file:///etc"):
        with pytest.raises(ValueError):
            repo.parse_url(bad)
    files = repo.files_from_zip(_zip({"shop/cart.py": PY, "node_modules/x/i.js": "x", "logo.png": "\0PNG",
                                      "dist/app.min.js": "x", "package-lock.json": "{}", "web/cart.ts": TS}))
    assert sorted(files) == ["shop/cart.py", "web/cart.ts"]


@pytest.fixture
def indexed(monkeypatch):
    files = repo.files_from_zip(_zip({"shop/cart.py": PY, "web/cart.ts": TS, "README.md": "# Shop\nA tiny shop."}))
    monkeypatch.setattr(repo, "download", lambda *a: _zip({"shop/cart.py": PY, "web/cart.ts": TS, "README.md": "# Shop\nA tiny shop."}))
    events = client.post("/api/coderag/index", json={"url": "https://github.com/acme/shop"}).text
    assert "event: done" in events and "event: progress" in events
    return files


def test_index_search_symbols_and_file(indexed):
    repos = client.get("/api/coderag/repos").json()["repos"]
    assert repos[0]["id"] == "acme-shop-default" and repos[0]["files"] == 3
    hits = client.post("/api/coderag/search", json={"repo": "acme-shop-default", "query": "get user by id", "mode": "bm25"}).json()["results"]
    assert hits[0]["symbol"] == "get_user_by_id"
    hy = client.post("/api/coderag/search", json={"repo": "acme-shop-default", "query": "cart price"}).json()["results"]
    assert hy and "ranks" in hy[0]
    s = client.get("/api/coderag/symbols", params={"repo": "acme-shop-default", "name": "priceOf"}).json()
    assert s["definitions"][0]["path"] == "web/cart.ts"
    f = client.get("/api/coderag/file", params={"repo": "acme-shop-default", "path": "shop/cart.py"}).json()
    assert f["text"] == PY and f["chunks"]
    assert client.get("/api/coderag/file", params={"repo": "acme-shop-default", "path": "../x"}).status_code == 404
    assert client.get("/api/coderag/file", params={"repo": "../etc", "path": "x"}).status_code == 404
    assert client.delete("/api/coderag/repos/acme-shop-default").status_code == 200
    assert client.post("/api/coderag/search", json={"repo": "acme-shop-default", "query": "x"}).status_code == 404


def test_ask_extractive_and_citation_check(indexed):
    body = client.post("/api/coderag/ask", json={"repo": "acme-shop-default", "query": "where is get_user_by_id?", "model": "echo:extractive"}).text
    events = {e.split("\n")[0][7:]: json.loads(e.split("\n")[1][6:]) for e in body.strip().split("\n\n")}
    assert events["citations"] and all(c["retrieved"] and c["exists"] for c in events["citations"])
    hits = [{"path": "a.py", "start": 10, "end": 20}]
    cs = ask.check_citations("See [a.py:12-14] and [a.py:50] and [b.py:1].", hits, {"a.py": "x\n" * 60})
    assert [(c["retrieved"], c["exists"]) for c in cs] == [(True, True), (False, True), (False, False)]


def test_rank_dedupes_files():
    hits = [{"path": "a"}, {"path": "a"}, {"path": "b"}]
    assert ask._rank(hits, ["b"]) == 2 and ask._rank(hits, ["c"]) is None
    assert index.repo_id("Acme", "Shop.js", "feature/x") == "acme-shop.js-feature-x"
