import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml import twotower as tt

client = TestClient(app)


@pytest.fixture(scope="module")
def d():
    return tt.dataset("synthetic")


def test_leave_last_out_split(d):
    for h, v, t in zip(d["train"], d["val"], d["test"]):
        if t is not None:
            assert t not in h and v not in h and v != t
    assert d["counts"].sum() == sum(map(len, d["train"]))


def test_baselines_and_metrics(d):
    pop = tt.evaluate(d, tt.popularity_scores)
    knn = tt.evaluate(d, tt.itemknn_scores)
    assert 0 < pop["recall"] < knn["recall"] <= 1 and pop["coverage"] < knn["coverage"]
    perfect = tt.evaluate(d, lambda d_, h: np.eye(d["n_items"])[d["test"][d["train"].index(h)]] if h in d["train"] else d["counts"])
    assert perfect["recall"] > 0.95 and perfect["ndcg"] > 0.95


def test_towers_shapes_and_padding(d):
    m = tt.TwoTower(d["n_items"], d["features"], 16)
    assert m.items().shape == (d["n_items"], 16)
    u = m.users(tt._pad([[1, 2], [3]], m.pad))
    assert u.shape == (2, 16) and np.allclose(u.norm(dim=-1).detach().numpy(), 1, atol=1e-5)
    single = m.users(tt._pad([[3]], m.pad))
    assert np.allclose(single.detach().numpy(), u[1:].detach().numpy(), atol=1e-5)  # padding doesn't change the user vector


def test_two_tower_learns(d):
    m = tt.train_model(d, epochs=3, dim=32)
    two = tt.evaluate(d, tt._scorer(m, d))
    assert two["recall"] > tt.evaluate(d, tt.popularity_scores)["recall"]


def test_train_job_and_recommend_api(monkeypatch):
    monkeypatch.setattr(tt, "train_model", lambda d, *a, **kw: tt.TwoTower(d["n_items"], d["features"], 8))
    assert client.post("/api/recs/two-tower/train", json={"dataset": "nope"}).status_code == 400
    assert client.post("/api/recs/two-tower/train", json={"dataset": "synthetic", "epochs": 1, "dim": 8}).status_code == 200
    for _ in range(100):
        s = client.get("/api/recs/two-tower/status").json()
        if s["state"] != "running":
            break
        time.sleep(0.1)
    assert s["state"] == "done", s
    assert [r["method"] for r in s["result"]["rows"]][-1] == "Two-tower"
    items = client.get("/api/recs/two-tower/items", params={"dataset": "synthetic", "q": "space"}).json()["items"]
    assert items and all("space" in i["title"] for i in items)
    hist = [i["id"] for i in items[:3]]
    r = client.post("/api/recs/two-tower/recommend", json={"dataset": "synthetic", "history": hist, "k": 5}).json()
    assert r["trained"] and set(r["lists"]) == {"classical", "itemknn", "popularity", "twotower"}
    assert all(len(v) == 5 and not set(hist) & {i["id"] for i in v} for v in r["lists"].values())
    assert client.post("/api/recs/two-tower/recommend", json={"dataset": "synthetic", "history": [10**6]}).status_code == 400
