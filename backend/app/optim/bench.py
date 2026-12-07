"""Speed vs accuracy benchmarks for an embedding model and a small LLM across optimization variants."""
import contextlib
import copy
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch

from app.config import get_settings
from app.optim import quant

LLM_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
EMB_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # a transformer encoder, independent of the configured embedder
SAMPLE = Path(__file__).resolve().parents[2] / "sample_data"
_lock = threading.Lock()


class BenchmarkBusy(RuntimeError):
    pass


@contextlib.contextmanager
def _exclusive():
    """One benchmark at a time; reject instead of queueing so waiting requests don't tie up API worker threads."""
    if not _lock.acquire(blocking=False):
        raise BenchmarkBusy("Another benchmark is running; try again when it finishes.")
    try:
        yield
    finally:
        _lock.release()


@contextlib.contextmanager
def _torch_threads(n: int):
    """Benchmarks pin the thread count; restore it so later inference in this process isn't affected."""
    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _timeit(fn, runs: int) -> list[float]:
    fn()  # warm-up: lazy init, allocator, kernel selection
    out = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return out


def _mean_pool(h: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None].astype(np.float32)
    e = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def _tickets() -> tuple[list[str], list[str]]:
    import json
    d = json.loads((SAMPLE / "support_tickets.json").read_text())
    return d["texts"], d["labels"]


def _probe_accuracy(emb: np.ndarray, labels: list[str]) -> float:
    """Downstream task: logistic-regression probe on the embeddings, 3-fold stratified CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    return float(cross_val_score(LogisticRegression(max_iter=2000), emb, labels, cv=cv).mean())


class _Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def _onnx_paths(model, tok, name: str) -> tuple[Path, Path, float]:
    """Export to ONNX once (cached), then quantize weights to int8 with ONNX Runtime."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    d = get_settings().data_dir / "optim" / name.replace("/", "--")
    d.mkdir(parents=True, exist_ok=True)
    fp32, int8 = d / "model.onnx", d / "model.int8.onnx"
    export_s = 0.0
    if not fp32.exists() or not int8.exists():
        t = time.perf_counter()
        ex = tok(["export example"], return_tensors="pt")
        axes = {"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "hidden": {0: "b", 1: "s"}}
        torch.onnx.export(_Wrap(model).eval(), (ex["input_ids"], ex["attention_mask"]), str(fp32), dynamo=False,
                          input_names=["input_ids", "attention_mask"], output_names=["hidden"],
                          dynamic_axes=axes, opset_version=17)
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        export_s = time.perf_counter() - t
    return fp32, int8, export_s


def embedding_benchmark(batch: int = 32, runs: int = 5, threads: int = 4) -> dict:
    import onnxruntime as ort
    from transformers import AutoModel, AutoTokenizer
    name = EMB_NAME
    texts, labels = _tickets()
    with _exclusive(), _torch_threads(threads):
        tok = AutoTokenizer.from_pretrained(name)
        base = AutoModel.from_pretrained(name, attn_implementation="eager").eval()  # SDPA masks don't trace to ONNX
        all_enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        bench_texts = (texts * (batch // len(texts) + 1))[:batch]
        enc = tok(bench_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        mask = all_enc["attention_mask"].numpy()

        def torch_variant(model):
            with torch.inference_mode():
                emb = _mean_pool(model(**all_enc).last_hidden_state.numpy(), mask)
                lat = _timeit(lambda: model(**enc), runs)
            return emb, lat

        fp32_onnx, int8_onnx, export_s = _onnx_paths(base, tok, name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads

        def onnx_variant(path):
            s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            run = lambda e: s.run(None, {"input_ids": e["input_ids"].numpy(), "attention_mask": e["attention_mask"].numpy()})[0]  # noqa: E731
            return _mean_pool(run(all_enc), mask), _timeit(lambda: run(enc), runs)

        variants = [
            ("PyTorch fp32", "baseline", lambda: torch_variant(base), quant.state_dict_mb(base)),
            ("PyTorch int8 dynamic", "int8 weights, dynamic activations", lambda: torch_variant(quant.int8_dynamic(base)),
             None),
            ("PyTorch int4 weight-only (simulated)", "4-bit groups of 32", lambda: torch_variant(quant.int4_weight_only(base)),
             quant.int4_size_mb(base)),
            ("ONNX Runtime fp32", "graph optimizations", lambda: onnx_variant(fp32_onnx), fp32_onnx.stat().st_size / 1e6),
            ("ONNX Runtime int8", "int8 weights", lambda: onnx_variant(int8_onnx), int8_onnx.stat().st_size / 1e6),
        ]
        rows, ref = [], None
        for label, note, fn, size in variants:
            if size is None:
                size = quant.state_dict_mb(quant.int8_dynamic(base))
            emb, lat = fn()
            ref = emb if ref is None else ref
            rows.append({"variant": label, "note": note, "size_mb": round(size, 1),
                         "p50_ms": round(float(np.median(lat)), 1), "throughput": round(batch / (np.median(lat) / 1000), 1),
                         "fidelity": round(float((emb * ref).sum(1).mean()), 4), "accuracy": round(_probe_accuracy(emb, labels), 3)})
    base_ms, base_mb = rows[0]["p50_ms"], rows[0]["size_mb"]
    for r in rows:
        r["speedup"], r["compression"] = round(base_ms / r["p50_ms"], 2), round(base_mb / r["size_mb"], 2)
    return {"model": name, "batch": batch, "runs": runs, "threads": threads, "export_s": round(export_s, 1),
            "task": f"support-ticket intent probe ({len(texts)} texts, {len(set(labels))} classes, 3-fold CV)", "rows": rows}


def _ppl(model, tok, text: str) -> float:
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
    with torch.inference_mode():
        loss = model(input_ids=ids, labels=ids).loss
    return float(math.exp(loss.float()))


def llm_benchmark(new_tokens: int = 32, threads: int = 4) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    text = (SAMPLE / "docs" / "llms_and_models.md").read_text()[:3000]
    prompt = "Explain what quantization does to a neural network in two sentences."
    with _exclusive(), _torch_threads(threads):
        tok = AutoTokenizer.from_pretrained(LLM_NAME)
        base = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=torch.float32).eval()
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        variants = [("fp32", lambda: base), ("bf16", lambda: copy.deepcopy(base).to(torch.bfloat16)),
                    ("int8 dynamic", lambda: quant.int8_dynamic(base)),
                    ("int4 weight-only (simulated)", lambda: quant.int4_weight_only(base))]
        rows = []
        for label, make in variants:
            model = make()
            size = quant.int4_size_mb(base) if label.startswith("int4") else quant.state_dict_mb(model)
            with torch.inference_mode():
                t = time.perf_counter()
                out = model.generate(**ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False)
                gen_s = time.perf_counter() - t
            n = out.shape[1] - ids["input_ids"].shape[1]
            rows.append({"variant": label, "size_mb": round(size, 1), "perplexity": round(_ppl(model, tok, text), 2),
                         "tokens_per_s": round(n / gen_s, 1),
                         "sample": tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()})
    for r in rows:
        r["ppl_increase_pct"] = round((r["perplexity"] / rows[0]["perplexity"] - 1) * 100, 2)
        r["speedup"] = round(r["tokens_per_s"] / rows[0]["tokens_per_s"], 2)
    return {"model": LLM_NAME, "new_tokens": new_tokens, "threads": threads, "rows": rows,
            "eval_text": "first 3,000 chars of sample_data/docs/llms_and_models.md"}

