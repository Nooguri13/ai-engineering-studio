import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM

from app.interp import explain, lens
from app.main import app

client = TestClient(app)
M = "HuggingFaceTB/SmolLM2-135M-Instruct"


class CharTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 60 + 2 for c in text]}

    def decode(self, ids):
        return "".join(chr(i + 30) for i in ids)


@pytest.fixture
def tiny(monkeypatch):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    model.config._attn_implementation = "eager"
    pair = (CharTok(), model)
    monkeypatch.setattr(lens, "load", lambda name: pair)
    return pair


def test_attention_rows_are_distributions(tiny):
    r = client.post("/api/interp/attention", json={"text": "hello world", "model": M, "layer": 1}).json()
    a = np.array(r["attention"])
    assert a.shape == (4, 11, 11) and r["layers"] == 2 and len(r["tokens"]) == 11
    assert np.allclose(a.sum(-1), 1, atol=0.01) and np.allclose(np.triu(a[0], 1), 0)  # causal
    assert np.array(r["stats"]["previous_token"]).shape == (2, 4)
    assert client.post("/api/interp/attention", json={"text": "hi", "model": M, "layer": 5}).status_code == 400
    assert client.post("/api/interp/attention", json={"text": "x" * 49, "model": M}).status_code == 400
    assert client.post("/api/interp/attention", json={"text": "hi", "model": "gpt2"}).status_code == 400


def test_head_stats_find_previous_token_head():
    T = 6
    att = np.zeros((1, 2, T, T))
    for i in range(T):
        att[0, 0, i, max(i - 1, 0)] = 1  # previous-token head
        att[0, 1, i, : i + 1] = 1 / (i + 1)  # uniform head
    s = lens.head_stats(att)
    assert s["previous_token"][0][0] == 1 and s["previous_token"][0][1] < 0.5
    assert s["entropy"][0][0] == 0 and s["entropy"][0][1] == 1


def test_logit_lens_last_layer_is_the_model(tiny):
    r = client.post("/api/interp/logit-lens", json={"text": "abcabc", "model": M}).json()
    assert r["layers"] == 2 and len(r["grid"]) == 3 and len(r["grid"][0]) == 6
    assert [g["token"] for g in r["grid"][-1]] == r["predicted"]
    assert r["target"][-1]["rank"] == [0] * 6 and all(0 <= s <= 2 for s in r["settles_at"])
    assert len(r["last"]) == 3 and len(r["last"][0]) == 5


def test_induction_scores(tiny):
    r = client.post("/api/interp/induction", json={"model": M, "length": 8}).json()
    assert np.array(r["score"]).shape == (2, 4) and len(r["tokens"]) == 16 and 0 <= r["copy_accuracy"] <= 1


def test_text_shap_credits_the_keyword(monkeypatch):
    def f(xs):
        p = np.array([1 / (1 + np.exp(-(3 * x.lower().split().count("refund") - 1))) for x in xs])
        return np.stack([1 - p, p], 1)
    monkeypatch.setattr(explain, "predictor", lambda s, labels=None: (f, ["other", "billing"]))
    r = client.post("/api/interp/shap/text", json={"text": "please send my refund today", "max_evals": 100}).json()
    assert r["predicted"] == "billing" and r["additivity_gap"] < 0.01
    vals = {t.strip(): v[1] for t, v in zip(r["tokens"], r["values"])}
    assert max(vals, key=vals.get) == "refund" and abs(vals["please"]) < 0.01
    assert r["deletion"][0]["shap"] < r["deletion"][0]["random"]
    seen = []
    monkeypatch.setattr(explain, "predictor", lambda s, labels=None: (lambda xs: (seen.extend(xs), f(xs))[1], ["other", "billing"]))
    r = client.post("/api/interp/shap/text", json={"text": "(MASKEDWORD refund, can't wait!)", "max_evals": 100}).json()
    assert "".join(r["tokens"]) == "(MASKEDWORD refund, can't wait!)" and r["additivity_gap"] < 0.01
    assert seen[0] == "(MASKEDWORD refund, can't wait!)" and all("MASK" not in x.replace("MASKEDWORD", "") for x in seen)
    one = client.post("/api/interp/shap/text", json={"text": "refund"}).json()
    assert one["tokens"] == ["refund"] and one["additivity_gap"] < 1e-6 and one["values"][0][1] > 0


def test_text_shap_validation():
    assert client.post("/api/interp/shap/text", json={"text": "hi", "classifier": "zero-shot", "labels": ["a"]}).status_code == 400
    assert client.post("/api/interp/shap/text", json={"text": "hi", "classifier": "model:nope"}).status_code == 400
    assert client.post("/api/interp/shap/text", json={"text": "word " * 61}).status_code == 400


def test_tabular_shap_explains_anomaly_score():
    r = client.get("/api/interp/shap/tabular").json()
    assert r["rows"] == 400 and r["flagged"] and 0 <= r["agreement"] <= 1
    row = r["row"]
    assert row["anomaly"] and row["index"] == r["flagged"][0]["index"] and set(row["shap"]) == set(r["features"])
    assert max(row["shap"], key=row["shap"].get) == r["flagged"][0]["shap_top"]
    assert client.get("/api/interp/shap/tabular?row=9999").status_code == 400
    assert client.get("/api/interp/models").json()["classifiers"][:2] == ["builtin", "zero-shot"]
