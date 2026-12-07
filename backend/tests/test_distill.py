import time

from fastapi.testclient import TestClient

from app.finetune import distill
from app.main import app

client = TestClient(app)


def _wait(path: str, timeout: float = 300):
    deadline = time.time() + timeout
    while (job := client.get(path).json())["status"] in ("queued", "running"):
        assert time.time() < deadline
        time.sleep(0.5)
    return job


def test_filters_and_helpers():
    assert distill.parse_label('```json\n{"support_ticket_type": "technical"}\n```') == "technical"
    assert distill.parse_label("Billing, not account") == "billing"
    assert distill.parse_label("no idea") is None
    assert distill.clean('Customer: "My card was charged twice."\n\nThanks!') == "My card was charged twice."
    assert distill.similar("I was charged twice for my subscription this month", "I was charged twice for my subscription")
    prompts = distill.plan(3)
    assert len(prompts) == 12 and len({p[1] for p in prompts}) == 12


def test_generation_with_fake_teacher_filters_bad_rows(monkeypatch):
    real = distill.real_tickets()[0]["text"]
    writes = iter(["My invoice shows a charge I never approved, please fix it.", "ok", real,
                   "My invoice shows a charge I never approved, please fix it!"] + ["Sync between my phone and laptop stopped working yesterday.", "Exporting reports to CSV fails with an error 500.",
                   "Please add a calendar view, it would help our team plan.", "My uploads get stuck at 99 percent every time."])

    class R:
        def __init__(self, text): self.text, self.cost_usd = text, 0.001

    def fake_chat(messages, model_id, temperature=0.3, max_tokens=512, feature="chat"):
        prompt = messages[-1]["content"]
        if prompt.startswith(distill.lora.TICKET_INSTRUCTION):
            return R('{"category": "billing"}' if "invoice" in prompt or "charge" in prompt else '{"category": "technical"}')
        return R(next(writes))

    monkeypatch.setattr(distill.llm, "chat", fake_chat)
    monkeypatch.setattr("app.routers.distill._teachers", lambda: [{"id": "fake:teacher"}])
    r = client.post("/api/distill/generate", json={"name": "fake-set", "teacher": "fake:teacher", "per_category": 2, "label_check": True})
    assert r.status_code == 200, r.text
    job = _wait(f"/api/distill/generate/jobs/{r.json()['id']}")
    assert job["status"] == "completed", job["error"]
    assert job["dropped"]["too short or too long"] == 1 and job["dropped"]["copies a test ticket"] == 1
    assert job["dropped"]["near-duplicate"] == 1
    assert job["dropped"]["teacher's label disagrees"] >= 1  # e.g. an "account" ticket the teacher calls technical
    assert {r["label"] for r in job["rows"]} <= {"billing", "technical"}
    assert job["teacher_eval"]["accuracy"] > 0 and len(job["teacher_eval"]["samples"]) == 48
    assert job["cost_usd"] > 0
    assert any(d["name"] == "fake-set" for d in client.get("/api/distill/datasets").json()["datasets"])
    assert client.delete("/api/distill/datasets/fake-set").json() == {"ok": True}


def test_template_teacher_end_to_end():
    assert client.post("/api/distill/generate", json={"name": "x", "teacher": "openai:nope"}).status_code == 400
    assert client.post("/api/distill/generate", json={"name": "bad name", "teacher": distill.TEMPLATE_TEACHER}).status_code == 422
    r = client.post("/api/distill/generate", json={"name": "tmpl", "teacher": distill.TEMPLATE_TEACHER, "per_category": 3})
    job = _wait(f"/api/distill/generate/jobs/{r.json()['id']}")
    assert job["status"] == "completed" and job["teacher_eval"] is None and len(job["rows"]) >= 5
    assert client.post("/api/distill/train", json={"name": "s", "dataset": "missing"}).status_code == 404
    dup = {"name": "tmpl", "teacher": distill.TEMPLATE_TEACHER, "per_category": 2}
    assert client.post("/api/distill/generate", json=dup).status_code == 409
    r = client.post("/api/distill/train", json={"name": "ci-student", "dataset": "tmpl", "epochs": 1, "max_len": 96})
    assert r.status_code == 200, r.text
    job = _wait(f"/api/finetune/jobs/{r.json()['id']}")
    assert job["status"] == "completed", job["error"]
    assert len(job["result"]["samples"]) == 48 and "ms_per_example" in job["result"]  # tested on every real ticket
    assert job["params"]["method"] == "distill"
    client.delete("/api/finetune/adapters/ci-student")
    client.delete("/api/distill/datasets/tmpl")


def test_failed_teacher_scoring_still_saves_dataset(monkeypatch):
    def boom(job):
        raise RuntimeError("Daily limit reached")

    class R:
        text, cost_usd = "", 0.0

    def fake_chat(messages, model_id, temperature=0.3, max_tokens=512, feature="chat"):
        r = R()
        r.text = distill.template_ticket(distill.random.Random(len(messages[-1]["content"])), messages[-1]["content"][-60:])
        return r

    monkeypatch.setattr(distill, "evaluate_teacher", boom)
    monkeypatch.setattr(distill.llm, "chat", fake_chat)
    monkeypatch.setattr("app.routers.distill._teachers", lambda: [{"id": "fake:teacher"}])
    r = client.post("/api/distill/generate", json={"name": "partial", "teacher": "fake:teacher", "per_category": 2,
                                                  "evaluate_teacher": True})
    assert r.status_code == 200, r.text
    job = _wait(f"/api/distill/generate/jobs/{r.json()['id']}")
    assert job["status"] == "completed", job["error"]
    assert "Daily limit reached" in job["teacher_eval_error"] and job["rows"]
    assert any(d["name"] == "partial" for d in client.get("/api/distill/datasets").json()["datasets"])
    client.delete("/api/distill/datasets/partial")
