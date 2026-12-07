import time

import torch
from fastapi.testclient import TestClient

from app.finetune import dpo
from app.main import app

client = TestClient(app)


def test_losses_reward_the_chosen_answer():
    ref = torch.zeros(2)
    good, bad = torch.tensor([-1.0, -1.0]), torch.tensor([-5.0, -5.0])
    for kind in dpo.LOSSES:
        separated, rewards = dpo.preference_loss(good, bad, ref, ref, 0.5, kind)
        reversed_, _ = dpo.preference_loss(bad, good, ref, ref, 0.5, kind)
        assert separated < reversed_ and (rewards > 0).all()
    untrained, _ = dpo.preference_loss(ref, ref, ref, ref, 0.1, "dpo")
    assert abs(untrained.item() - 0.6931) < 1e-3  # log 2: the policy equals the reference


def test_answer_check_and_validation():
    assert dpo._has_answer("Paris.", "The French capital is Paris.")
    assert not dpo._has_answer("Mars.", "Jupiter is the largest planet.")
    assert client.post("/api/finetune/preference/jobs", json={"name": "x", "loss": "ppo"}).status_code == 422
    assert client.post("/api/finetune/preference/jobs", json={"name": "x", "pairs": [{"prompt": "a", "chosen": "b", "rejected": "c"}]}).status_code == 422
    assert len(client.get("/api/finetune/preference/sample-dataset").json()["pairs"]) >= 20


def test_preference_job_end_to_end():
    r = client.post("/api/finetune/preference/jobs", json={"name": "ci-dpo", "epochs": 1, "batch_size": 8, "max_len": 96})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    deadline = time.time() + 300
    while (job := client.get(f"/api/finetune/jobs/{job_id}").json())["status"] in ("queued", "running"):
        assert time.time() < deadline
        time.sleep(1)
    assert job["status"] == "completed", job["error"]
    assert job["total_steps"] == len(job["losses"]) == 4
    assert job["losses"][-1]["loss"] < job["losses"][0]["loss"]
    assert "reward_accuracy" in job["result"] and len(job["result"]["samples"]) == len(job["baseline"]["samples"])
    adapter = next(a for a in client.get("/api/finetune/adapters").json()["adapters"] if a["name"] == "ci-dpo")
    assert adapter["method"] == "dpo"
    assert client.delete("/api/finetune/adapters/ci-dpo").json() == {"ok": True}
