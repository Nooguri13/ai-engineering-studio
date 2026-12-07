import torch
from fastapi.testclient import TestClient

from app.main import app
from app.optim import quant

client = TestClient(app)


def _tiny():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8)).eval()


def test_int4_rounds_to_16_levels_per_group_and_keeps_original():
    m = _tiny()
    before = m[0].weight.clone()
    q = quant.int4_weight_only(m, group=32)
    assert torch.equal(m[0].weight, before)
    g = q[0].weight.reshape(64, -1, 32)
    assert all(len(torch.unique(row)) <= 16 for row in g.reshape(-1, 32))
    x = torch.randn(4, 64)
    assert torch.allclose(q(x), m(x), atol=0.2)
    assert quant.int4_size_mb(m) < quant.state_dict_mb(m)


def test_int8_dynamic_shrinks_and_stays_close():
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 16)).eval()
    q = quant.int8_dynamic(m)
    x = torch.randn(8, 256)
    assert torch.nn.functional.cosine_similarity(q(x), m(x)).min() > 0.99
    assert quant.state_dict_mb(q) < quant.state_dict_mb(m) / 2


def test_memory_estimate_api():
    r = client.post("/api/optimize/memory", json={"params_b": 8, "context": 8192}).json()
    assert r["16"]["weights_gb"] == 16.0 and r["4"]["weights_gb"] == 4.0
    assert r["16"]["kv_cache_gb"] == r["4"]["kv_cache_gb"] > 1


def test_embedding_benchmark_api():
    r = client.post("/api/optimize/embedding", json={"batch": 4, "runs": 1, "threads": 1}).json()
    rows = {x["variant"]: x for x in r["rows"]}
    assert len(rows) == 5 and rows["PyTorch fp32"]["fidelity"] == 1.0
    assert rows["ONNX Runtime fp32"]["fidelity"] > 0.999
    assert rows["ONNX Runtime int8"]["size_mb"] < rows["ONNX Runtime fp32"]["size_mb"] / 3
    assert client.get("/api/optimize/results").json()["embedding"]["batch"] == 4
    assert client.post("/api/optimize/llm", json={}).status_code == 400


def test_busy_benchmark_rejected_and_threads_restored():
    from app.optim import bench
    before = torch.get_num_threads()
    with bench._exclusive():
        r = client.post("/api/optimize/embedding", json={"batch": 4, "runs": 1, "threads": 1})
        assert r.status_code == 409
    with bench._torch_threads(1):
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == before
