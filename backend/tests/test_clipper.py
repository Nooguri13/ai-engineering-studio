import io
import json
import zipfile

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
URL = "https://example.com/blog/vector-databases"
ARTICLE = ("Vector databases store embeddings and support fast approximate nearest neighbour search. "
           "HNSW builds a layered graph so a query only visits a small part of the index. "
           "Contact the author at jane.doe@example.com for questions. ") * 5


def _clips(url=URL):
    return [c for c in client.get("/api/clipper/clips").json()["clips"] if c["url"] == url]


def test_save_page_redacts_and_replaces():
    r = client.post("/api/clipper/page", json={"url": URL, "title": "Vector DBs 101", "text": ARTICLE})
    assert r.status_code == 200, r.text
    first = r.json()
    assert first["kind"] == "page" and first["redactions"] == 5 and first["replaced"] == 0
    hits = client.post("/api/rag/search", json={"query": "HNSW layered graph", "k": 1}).json()["results"]
    assert hits[0]["metadata"]["source"] == f"[page] Vector DBs 101 <{URL}>"
    assert "jane.doe@example.com" not in json.dumps(hits)

    again = client.post("/api/clipper/page", json={"url": URL, "title": "Vector DBs 101 (updated)", "text": ARTICLE}).json()
    assert again["replaced"] == 1
    sel = client.post("/api/clipper/page", json={"url": URL, "title": "Vector DBs 101", "text": "HNSW is a graph index.",
                                                 "selection": True}).json()
    assert sel["kind"] == "selection" and sel["replaced"] == 0
    kinds = sorted(c["kind"] for c in _clips())
    assert kinds == ["page", "selection"]
    assert next(c for c in _clips() if c["kind"] == "page")["title"] == "Vector DBs 101 (updated)"


def test_z_rejects_bad_input():
    assert client.post("/api/clipper/page", json={"url": "javascript:alert(1)", "text": "x" * 100}).status_code == 422
    assert client.post("/api/clipper/page", json={"url": URL, "text": "   "}).status_code == 400
    assert _clips(), "a rejected re-clip must not delete the saved copy"
    assert client.post("/api/clipper/summarize", json={"url": URL, "text": "too short"}).status_code == 400


def test_summarize_stuff_and_map_reduce_and_save():
    short = client.post("/api/clipper/summarize", json={"url": URL, "title": "t", "text": ARTICLE}).json()
    assert short["strategy"] == "stuff" and short["chunks"] == 1 and "HNSW" in short["summary"]
    assert "cannot answer free-form" not in short["summary"]
    url = "https://example.com/long"
    long = client.post("/api/clipper/summarize",
                       json={"url": url, "title": "Long read", "text": ARTICLE * 12, "style": "bullets", "save": True}).json()
    assert long["strategy"] == "map_reduce" and long["chunks"] > 1
    assert long["usage"]["input_tokens"] > 0 and long["saved"]
    assert [c["kind"] for c in _clips(url)] == ["summary"]


def test_ask_page_without_saving():
    url = "https://example.com/unsaved"
    text = "Cats sleep a lot. " * 30 + "The Eiffel Tower is in Paris and was finished in 1889. " + "Dogs bark. " * 30
    r = client.post("/api/clipper/ask", json={"url": url, "title": "Mixed", "text": text,
                                              "question": "When was the Eiffel Tower finished?", "k": 2}).json()
    assert "1889" in r["excerpts"][0]["text"] and "1889" in r["answer"]
    assert _clips(url) == []


def test_extension_zip_is_valid_mv3():
    r = client.get("/api/clipper/extension.zip")
    assert r.status_code == 200
    z = zipfile.ZipFile(io.BytesIO(r.content))
    manifest = json.loads(z.read("ai-studio-clipper/manifest.json"))
    assert manifest["manifest_version"] == 3
    names = set(z.namelist())
    for f in [manifest["background"]["service_worker"], manifest["action"]["default_popup"], manifest["options_page"],
              *manifest["icons"].values()]:
        assert f"ai-studio-clipper/{f}" in names


def test_signed_url_params_are_not_stored():
    from app.routers.clipper import clean_url

    signed = "https://files.example.com/doc?id=7&X-Amz-Signature=abc123&token=secret#part"
    r = client.post("/api/clipper/page", json={"url": signed, "title": "Signed doc", "text": ARTICLE}).json()
    assert "abc123" not in r["source"] and "secret" not in r["source"] and "id=7" in r["source"]
    assert _clips(clean_url(signed))
    masked = clean_url("https://s.example.com/p?APIkey=x1&accessToken=y2&page=2")
    assert "x1" not in masked and "y2" not in masked and "page=2" in masked
    assert clean_url("https://shop.example.com/?productCode=A1") != clean_url("https://shop.example.com/?productCode=B2")
    assert clean_url("https://app.example.com/#/docs/2") == "https://app.example.com/#/docs/2"
    assert clean_url("https://app.example.com/cb#access_token=x") == "https://app.example.com/cb"


def test_title_cannot_spoof_clip_kind():
    url = "https://example.com/weekly"
    client.post("/api/clipper/page", json={"url": url, "title": "Summary: Weekly notes", "text": ARTICLE})
    client.post("/api/clipper/summarize", json={"url": url, "title": "Summary: Weekly notes", "text": ARTICLE, "save": True})
    assert sorted(c["kind"] for c in _clips(url)) == ["page", "summary"]
