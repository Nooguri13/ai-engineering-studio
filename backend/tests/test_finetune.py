import time

from fastapi.testclient import TestClient

from app.finetune import lora
from app.main import app

client = TestClient(app)


def test_encode_masks_prompt_tokens():
    tok, _ = lora._load_base("HuggingFaceTB/SmolLM2-135M-Instruct")
    ex = lora.ticket_dataset()[0]
    ids, labels = lora.encode(tok, ex, 256)
    answer = [t for t in labels if t != -100]
    assert len(ids) == len(labels) and labels[0] == -100
    assert tok.decode(answer, skip_special_tokens=True) == ex["completion"]
    long_answer = " ".join(["billing"] * 60)
    ids, labels = lora.encode(tok, {"prompt": "hi", "completion": long_answer}, 256)
    assert tok.decode([t for t in labels if t != -100], skip_special_tokens=True) == long_answer
    ids, labels = lora.encode(tok, {"prompt": "word " * 500, "completion": ex["completion"]}, 64)
    assert len(ids) == len(labels) == 64 and tok.decode([t for t in labels if t != -100], skip_special_tokens=True) == ex["completion"]


def test_job_validation():
    assert client.post("/api/finetune/jobs", json={"name": "../evil"}).status_code == 422
    assert client.post("/api/finetune/jobs", json={"name": "ok", "base_model": "gpt2"}).status_code == 422
    assert client.post("/api/finetune/jobs", json={"name": "ok", "examples": [{"prompt": "a", "completion": "b"}]}).status_code == 422


def test_lora_job_end_to_end():
    r = client.post("/api/finetune/jobs", json={"name": "ci-tickets", "epochs": 1, "batch_size": 8, "max_len": 64})
    assert r.status_code == 200
    job_id = r.json()["id"]
    deadline = time.time() + 300
    while (job := client.get(f"/api/finetune/jobs/{job_id}").json())["status"] in ("queued", "running"):
        assert time.time() < deadline
        time.sleep(1)
    assert job["status"] == "completed", job["error"]
    assert job["total_steps"] == len(job["losses"]) == 5
    assert 0 < job["trainable_params"] < job["total_params"] * 0.01
    assert any(a["name"] == "ci-tickets" for a in client.get("/api/finetune/adapters").json()["adapters"])
    assert client.post("/api/finetune/jobs", json={"name": "ci-tickets"}).status_code == 409
    out = client.post("/api/finetune/compare", json={"adapter": "ci-tickets", "prompt": "Ticket: I forgot my password", "max_new_tokens": 8}).json()
    assert set(out) == {"fine_tuned", "base", "latency_ms"}
    assert client.delete("/api/finetune/adapters/ci-tickets").json() == {"ok": True}
    assert client.post("/api/finetune/compare", json={"adapter": "ci-tickets", "prompt": "x"}).status_code == 404
