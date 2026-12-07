"""Multimodal tests with real CLIP + BLIP on CPU (image generation is too heavy for CI and is not run here)."""
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)
IMAGES = Path(__file__).resolve().parents[1] / "sample_data" / "images"


def _upload(name: str):
    return {"file": (name, (IMAGES / name).read_bytes(), "image/jpeg")}


def test_gallery_search_caption_and_zero_shot():
    r = client.post("/api/vision/samples").json()
    assert r["total"] >= 12
    assert client.post("/api/vision/samples").json()["added"] == 0
    for query, expected in [("a dog playing outside", "golden-retriever.jpg"), ("italian food", "pizza.jpg"),
                            ("boat on the sea", "sailboat.jpg")]:
        hits = client.post("/api/vision/search", json={"query": query, "k": 3}).json()["results"]
        assert hits[0]["source"] == expected, (query, hits)
    hits = client.post("/api/vision/search/image", files=_upload("cat-window.jpg"), data={"k": "2"}).json()["results"]
    assert hits[0]["source"] == "cat-window.jpg" and hits[0]["score"] > 0.95
    cap = client.post("/api/vision/caption", files=_upload("red-sports-car.jpg")).json()
    assert "car" in cap["caption"]
    scores = client.post("/api/vision/classify", files=_upload("fruit-bowl.jpg"),
                         data={"labels": "car, dog, bowl of fruit, city"}).json()["scores"]
    assert scores[0]["label"] == "bowl of fruit" and abs(sum(s["score"] for s in scores) - 1) < 1e-3


def test_upload_file_and_delete():
    img = client.post("/api/vision/images", files=_upload("snowy-cabin.jpg")).json()
    assert client.get(f"/api/vision/images/{img['id']}/file").headers["content-type"] == "image/jpeg"
    assert client.delete(f"/api/vision/images/{img['id']}").status_code == 200
    assert client.get(f"/api/vision/images/{img['id']}/file").status_code == 404


def test_validation():
    assert client.post("/api/vision/caption", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert client.post("/api/vision/classify", files=_upload("pizza.jpg"), data={"labels": "pizza"}).status_code == 400
    assert client.get("/api/vision/images/..%2F..%2Fetc/file").status_code == 404
    assert client.post("/api/vision/generate", json={"prompt": "x", "size": 1000}).status_code == 422
    assert client.post("/api/vision/generate", json={"prompt": "x", "steps": 500}).status_code == 422
    big = io.BytesIO()
    Image.new("RGB", (8, 8)).save(big, "PNG")
    assert client.post("/api/vision/caption", files={"file": ("ok.png", big.getvalue(), "image/png")}).status_code == 200
