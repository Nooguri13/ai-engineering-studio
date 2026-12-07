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


def test_split_and_batch_keep_pairs_comparable():
    from app.finetune import lora

    pairs = [{"prompt": f"q{i % 5}", "chosen": "a", "rejected": "b"} for i in range(20)]
    train, held = dpo.split_by_prompt(pairs)
    assert held and train and not {p["prompt"] for p in train} & {p["prompt"] for p in held}
    tok, _ = lora._load_base("HuggingFaceTB/SmolLM2-135M-Instruct")
    b = dpo._batch(tok, [{"prompt": "word " * 60, "chosen": "Yes.", "rejected": "No, " * 40}], 64)
    prompt_len = lambda row: int((b["labels"][row] == -100).logical_and(b["attention_mask"][row] == 1).sum())  # noqa: E731
    assert prompt_len(0) == prompt_len(1)
    assert b["input_ids"][0, :prompt_len(0)].tolist() == b["input_ids"][1, :prompt_len(1)].tolist()


def test_answer_check_and_validation():
    assert dpo._has_answer("Paris.", "The French capital is Paris.")
    assert not dpo._has_answer("Mars.", "Jupiter is the largest planet.")
    assert client.post("/api/finetune/preference/jobs", json={"name": "x", "loss": "ppo"}).status_code == 422
    assert client.post("/api/finetune/preference/jobs", json={"name": "x", "pairs": [{"prompt": "a", "chosen": "b", "rejected": "c"}]}).status_code == 422
    same = [{"prompt": "a", "chosen": "b", "rejected": "c"}] * 6
    assert client.post("/api/finetune/preference/jobs", json={"name": "x", "pairs": same}).status_code == 422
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
