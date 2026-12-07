"""LoRA fine-tuning of a small causal LM on CPU: data formatting, training loop, evaluation and inference."""
import contextvars
import json
import math
import random
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from app.core.auth import user_data_dir, user_scope

BASE_MODELS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "135M params, fastest on CPU (about 1 minute for the sample)",
    "Qwen/Qwen2.5-0.5B-Instruct": "494M params, better quality, about 4x slower",
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
OPENAI_TRAINING_PRICE_PER_M = 3.00  # gpt-4o-mini fine-tuning, USD per 1M training tokens
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAMPLES = Path(__file__).resolve().parents[2] / "sample_data"
TICKET_INSTRUCTION = "Classify the support ticket into billing, technical, account or feedback. Reply with JSON only."


def adapters_dir() -> Path:
    d = user_data_dir() / "adapters"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ticket_dataset() -> list[dict]:
    data = json.loads((SAMPLES / "support_tickets.json").read_text())
    return [{"prompt": f"{TICKET_INSTRUCTION}\nTicket: {t}", "completion": json.dumps({"category": label})}
            for t, label in zip(data["texts"], data["labels"])]


def train_eval_split(examples: list[dict], eval_frac: float = 0.2, seed: int = 0) -> tuple[list[dict], list[dict]]:
    rows = examples[:]
    random.Random(seed).shuffle(rows)
    n_eval = max(1, round(len(rows) * eval_frac))
    return rows[n_eval:], rows[:n_eval]


def _prompt_text(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def encode(tok, ex: dict, max_len: int) -> tuple[list[int], list[int]]:
    """Tokenize prompt + completion; labels are -100 on prompt tokens so loss is only on the answer.

    Over-long examples lose the start of the prompt, never the whole answer, so every row has a training target."""
    p_ids = tok(_prompt_text(tok, ex["prompt"]), add_special_tokens=False)["input_ids"]
    c_ids = tok(ex["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    c_ids = c_ids[: max(max_len - len(p_ids), max_len // 2)]
    p_ids = p_ids[len(p_ids) + len(c_ids) - max_len:] if len(p_ids) + len(c_ids) > max_len else p_ids
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int):
    import torch

    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        labels[i, : len(y)] = torch.tensor(y)
        mask[i, : len(x)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def generate(model, tok, prompt: str, max_new_tokens: int = 32) -> str:
    import torch

    enc = tok(_prompt_text(tok, prompt), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _matches(output: str, expected: str) -> bool:
    try:
        return json.loads(output) == json.loads(expected)
    except (json.JSONDecodeError, TypeError):
        return output.strip().lower() == expected.strip().lower()


def evaluate(model, tok, examples: list[dict]) -> dict:
    model.eval()
    samples, t0 = [], time.perf_counter()
    for ex in examples:
        out = generate(model, tok, ex["prompt"], len(tok(ex["completion"], add_special_tokens=False)["input_ids"]) + 8)
        samples.append({"prompt": ex["prompt"], "expected": ex["completion"], "output": out, "correct": _matches(out, ex["completion"])})
    return {"accuracy": round(sum(s["correct"] for s in samples) / max(len(samples), 1), 4), "samples": samples,
            "ms_per_example": round((time.perf_counter() - t0) * 1000 / max(len(samples), 1))}


def _load_base(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(name, dtype="float32")


@dataclass
class Job:
    name: str
    base_model: str
    params: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    phase: str = "Queued"
    step: int = 0
    total_steps: int = 0
    losses: list = field(default_factory=list)
    baseline: dict | None = None
    result: dict | None = None
    trainable_params: int = 0
    total_params: int = 0
    train_tokens: int = 0
    openai_cost_estimate: float = 0.0
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    cancel: bool = False
    owner: str | None = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("cancel")
        d.pop("owner")
        d["elapsed_s"] = round((self.finished or time.time()) - self.started, 1)
        return d


JOBS: dict[str, Job] = {}
_train_lock = threading.Lock()


class Cancelled(Exception):
    pass


def _run(job: Job, train: list[dict], evals: list[dict]) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    p = job.params
    try:
        job.status, job.phase = "running", "Loading base model"
        torch.manual_seed(0)
        tok, model = _load_base(job.base_model)
        job.phase = "Evaluating base model (before training)"
        job.baseline = evaluate(model, tok, evals)

        model = get_peft_model(model, LoraConfig(r=p["rank"], lora_alpha=p["alpha"], lora_dropout=0.05,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        job.trainable_params, job.total_params = model.get_nb_trainable_parameters()
        encoded = [encode(tok, ex, p["max_len"]) for ex in train]
        job.train_tokens = sum(len(ids) for ids, _ in encoded) * p["epochs"]
        job.openai_cost_estimate = round(job.train_tokens / 1e6 * OPENAI_TRAINING_PRICE_PER_M, 6)
        steps_per_epoch = math.ceil(len(encoded) / p["batch_size"])
        job.total_steps = steps_per_epoch * p["epochs"]
        opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=p["learning_rate"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / job.total_steps)

        job.phase = "Training LoRA adapter"
        model.train()
        rng = random.Random(0)
        for epoch in range(p["epochs"]):
            rng.shuffle(encoded)
            for b in range(steps_per_epoch):
                if job.cancel:
                    raise Cancelled
                loss = model(**collate(encoded[b * p["batch_size"]:(b + 1) * p["batch_size"]], tok.pad_token_id)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                job.step += 1
                job.losses.append({"step": job.step, "epoch": epoch + 1, "loss": round(loss.item(), 4)})

        job.phase = "Evaluating fine-tuned model"
        job.result = evaluate(model, tok, evals)
        if job.cancel:
            raise Cancelled
        out = adapters_dir() / job.name
        model.save_pretrained(out)
        meta = {"name": job.name, "base_model": job.base_model, "params": p, "created": time.time(),
                "train_examples": len(train), "eval_examples": len(evals), "trainable_params": job.trainable_params,
                "baseline_accuracy": job.baseline["accuracy"], "accuracy": job.result["accuracy"],
                "final_loss": job.losses[-1]["loss"] if job.losses else None}
        (out / "studio_meta.json").write_text(json.dumps(meta, indent=2))
        _load_adapter.cache_clear()
        job.status, job.phase = "completed", "Done"
    except Cancelled:
        job.status, job.phase = "cancelled", "Cancelled"
    except Exception as e:  # noqa: BLE001
        job.status, job.phase, job.error = "failed", "Failed", str(e)
    finally:
        job.finished = time.time()
        _train_lock.release()


def start_job(name: str, base_model: str, examples: list[dict], params: dict, evals: list[dict] | None = None) -> Job:
    """Trains on `examples`; evaluates on `evals` when given, else on a held-out 20% of `examples`."""
    if not _train_lock.acquire(blocking=False):
        raise RuntimeError("A fine-tuning job is already running; wait for it or cancel it")
    train, evals = (examples, evals) if evals else train_eval_split(examples)
    job = Job(name=name, base_model=base_model, params=params, owner=user_scope())
    JOBS[job.id] = job
    # copy_context: the training thread saves the adapter into the signed-in user's folder
    threading.Thread(target=contextvars.copy_context().run, args=(_run, job, train, evals), daemon=True).start()
    return job


def list_adapters() -> list[dict]:
    return [json.loads(m.read_text()) for m in sorted(adapters_dir().glob("*/studio_meta.json"))]


def user_jobs() -> list[Job]:
    uid = user_scope()
    return [j for j in JOBS.values() if j.owner == uid]


@lru_cache(maxsize=2)
def _load_adapter(path: Path):
    from peft import PeftModel

    meta = json.loads((path / "studio_meta.json").read_text())
    tok, base = _load_base(meta["base_model"])
    model = PeftModel.from_pretrained(base, path)
    model.eval()
    return tok, model, threading.Lock()


def compare(name: str, prompt: str, max_new_tokens: int = 48) -> dict:
    """Generate with the adapter on and off, from the same weights in memory."""
    tok, model, lock = _load_adapter(adapters_dir() / name)
    with lock:
        t0 = time.perf_counter()
        tuned = generate(model, tok, prompt, max_new_tokens)
        t1 = time.perf_counter()
        with model.disable_adapter():
            base = generate(model, tok, prompt, max_new_tokens)
        t2 = time.perf_counter()
    return {"fine_tuned": tuned, "base": base, "latency_ms": {"fine_tuned": round((t1 - t0) * 1000), "base": round((t2 - t1) * 1000)}}
