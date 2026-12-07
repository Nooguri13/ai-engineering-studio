"""Preference tuning (DPO / IPO / hinge) of a small causal LM with a LoRA adapter, on CPU.

Instead of copying target answers (SFT), the model sees pairs of answers to the same prompt, one preferred
("chosen") and one not ("rejected"), and learns to raise the chosen answer's probability relative to the
rejected one. The frozen base model is the reference that keeps the policy from drifting too far (the KL
anchor that RLHF gets from a separate reward model and PPO; DPO folds both into one classification loss).
"""
import contextvars
import json
import math
import random
import re
import threading
import time

from app.core.auth import user_scope
from app.finetune import lora

LOSSES = {
    "dpo": "Sigmoid loss from the DPO paper: -log σ(β·margin)",
    "ipo": "IPO: squared distance of the margin from 1/(2β); less prone to overfitting easy pairs",
    "hinge": "Hinge (SLiC): max(0, 1 - β·margin); stops pushing once a pair is separated",
}

CONCISE_WORDS = 15


def _has_answer(reference: str, output: str) -> bool:
    """At least half of the reference answer's content words appear in the output."""
    words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower().replace(",", "")))  # noqa: E731
    ref = {w for w in words(reference) if len(w) > 3 or w.isdigit()} or words(reference)
    if not ref:  # symbol-only answer such as "+" or "π": require it verbatim
        return bool(reference.strip()) and reference.strip() in output
    return len(ref & words(output)) >= len(ref) / 2


def split_by_prompt(pairs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Held-out prompts never appear in training, even when several pairs share a prompt."""
    train_p, eval_p = lora.train_eval_split(list(dict.fromkeys(p["prompt"] for p in pairs)))
    held = set(eval_p)
    return [p for p in pairs if p["prompt"] not in held], [p for p in pairs if p["prompt"] in held]


def sample_pairs() -> dict:
    return json.loads((lora.SAMPLES / "preference_pairs.json").read_text())


def _batch(tok, pairs: list[dict], max_len: int) -> dict:
    """Chosen sequences first, then rejected, in one padded batch; labels mask the prompt."""
    rows: dict[str, list] = {"chosen": [], "rejected": []}
    for p in pairs:
        p_ids = tok(lora._prompt_text(tok, p["prompt"]), add_special_tokens=False)["input_ids"]
        answers = {k: tok(p[k] + tok.eos_token, add_special_tokens=False)["input_ids"] for k in rows}
        answers = {k: a[: max(max_len - len(p_ids), max_len // 2)] for k, a in answers.items()}
        # both answers are scored after the same (possibly left-truncated) prompt
        keep = p_ids[max(0, len(p_ids) + max(len(a) for a in answers.values()) - max_len):]
        for k, a in answers.items():
            rows[k].append((keep + a, [-100] * len(keep) + a))
    return lora.collate(rows["chosen"] + rows["rejected"], tok.pad_token_id)


def seq_logps(model, batch: dict):
    """Sum and count of the log-probabilities of each sequence's answer tokens."""
    import torch

    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    lp = torch.log_softmax(logits.float(), -1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1), mask.sum(-1)


def preference_loss(pi_c, pi_r, ref_c, ref_r, beta: float, kind: str = "dpo"):
    """Returns (loss, per-pair implicit reward margin). The implicit reward of an answer is β·log(π/π_ref)."""
    import torch.nn.functional as F

    margin = (pi_c - ref_c) - (pi_r - ref_r)
    if kind == "ipo":
        loss = (margin - 1 / (2 * beta)) ** 2
    elif kind == "hinge":
        loss = F.relu(1 - beta * margin)
    else:
        loss = -F.logsigmoid(beta * margin)
    return loss.mean(), beta * margin


def _score_pairs(model, tok, pairs: list[dict], max_len: int, batch_size: int = 8):
    import torch

    out_c, out_r, n_c, n_r = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            s, n = seq_logps(model, _batch(tok, chunk, max_len))
            k = len(chunk)
            out_c += s[:k].tolist(); out_r += s[k:].tolist(); n_c += n[:k].tolist(); n_r += n[k:].tolist()
    return out_c, out_r, n_c, n_r


def evaluate(model, tok, pairs: list[dict], max_len: int, ref: tuple | None = None, max_new_tokens: int = 48,
             job: lora.Job | None = None) -> dict:
    """How the model ranks held-out pairs, plus what it actually writes for their prompts."""
    model.eval()
    c, r, nc, nr = _score_pairs(model, tok, pairs, max_len)
    # length-normalised, so the shorter chosen answers don't win just by having fewer tokens
    prefers = [a / x > b / y for a, b, x, y in zip(c, r, nc, nr)]
    res = {"preference_accuracy": round(sum(prefers) / len(pairs), 4), "chosen_logp": round(sum(c) / len(c), 2),
           "rejected_logp": round(sum(r) / len(r), 2)}
    if ref:
        margins = [(a - ra) - (b - rb) for a, b, ra, rb in zip(c, r, ref[0], ref[1])]
        res["reward_accuracy"] = round(sum(m > 0 for m in margins) / len(margins), 4)
        res["mean_margin"] = round(sum(margins) / len(margins), 3)
    samples, answers = [], {}
    for p in pairs:
        answers.setdefault(p["prompt"], []).append(p["chosen"])
    for prompt, chosen in answers.items():  # one generation per held-out prompt; any of its chosen answers counts
        if job and job.cancel:
            raise lora.Cancelled
        text = lora.generate(model, tok, prompt, max_new_tokens)
        samples.append({"prompt": prompt, "chosen": chosen[0], "output": text, "words": len(text.split()),
                        "concise": len(text.split()) <= CONCISE_WORDS, "has_answer": any(_has_answer(c, text) for c in chosen)})
    res["samples"] = samples
    res["avg_words"] = round(sum(s["words"] for s in samples) / len(samples), 1)
    for k, name in (("concise", "concise_rate"), ("has_answer", "answer_rate")):
        res[name] = round(sum(s[k] for s in samples) / len(samples), 4)
    res["accuracy"] = res["concise_rate"]  # the Fine-tuning Lab's adapter list shows this as before → after
    return res, (c, r)


def _run(job: lora.Job, train: list[dict], evals: list[dict]) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    p = job.params
    try:
        job.status, job.phase = "running", "Loading base model"
        torch.manual_seed(0)
        tok, model = lora._load_base(job.base_model)
        job.phase = "Scoring pairs with the reference model"
        job.baseline, ref_eval = evaluate(model, tok, evals, p["max_len"], job=job)
        ref_c, ref_r, _, _ = _score_pairs(model, tok, train, p["max_len"])
        ref = {i: (ref_c[i], ref_r[i]) for i in range(len(train))}

        model = get_peft_model(model, LoraConfig(r=p["rank"], lora_alpha=p["alpha"], lora_dropout=0.0,
                                                 target_modules=lora.LORA_TARGETS, task_type="CAUSAL_LM"))
        job.trainable_params, job.total_params = model.get_nb_trainable_parameters()
        job.train_tokens = sum(len(lora.encode(tok, {"prompt": x["prompt"], "completion": x[k]}, p["max_len"])[0])
                               for x in train for k in ("chosen", "rejected")) * p["epochs"]
        job.openai_cost_estimate = round(job.train_tokens / 1e6 * lora.OPENAI_TRAINING_PRICE_PER_M, 6)
        steps_per_epoch = math.ceil(len(train) / p["batch_size"])
        job.total_steps = steps_per_epoch * p["epochs"]
        opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=p["learning_rate"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / job.total_steps)

        job.phase = f"Training LoRA adapter with {p['loss'].upper()}"
        model.train()
        order = list(range(len(train)))
        rng = random.Random(0)
        for epoch in range(p["epochs"]):
            rng.shuffle(order)
            for b in range(steps_per_epoch):
                if job.cancel:
                    raise lora.Cancelled
                idx = order[b * p["batch_size"]:(b + 1) * p["batch_size"]]
                s, _ = seq_logps(model, _batch(tok, [train[i] for i in idx], p["max_len"]))
                k = len(idx)
                rc = torch.tensor([ref[i][0] for i in idx])
                rr = torch.tensor([ref[i][1] for i in idx])
                loss, rewards = preference_loss(s[:k], s[k:], rc, rr, p["beta"], p["loss"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                job.step += 1
                job.losses.append({"step": job.step, "epoch": epoch + 1, "loss": round(loss.item(), 4),
                                   "reward_accuracy": round((rewards > 0).float().mean().item(), 3),
                                   "margin": round(rewards.mean().item(), 3)})

        job.phase = "Evaluating tuned model"
        job.result, _ = evaluate(model, tok, evals, p["max_len"], ref=ref_eval, job=job)
        if job.cancel:
            raise lora.Cancelled
        out = lora.adapters_dir() / job.name
        model.save_pretrained(out)
        meta = {"name": job.name, "base_model": job.base_model, "params": p, "method": p["loss"], "created": time.time(),
                "train_examples": len(train), "eval_examples": len(evals), "trainable_params": job.trainable_params,
                "baseline_accuracy": job.baseline["accuracy"], "accuracy": job.result["accuracy"],
                "final_loss": job.losses[-1]["loss"] if job.losses else None}
        (out / "studio_meta.json").write_text(json.dumps(meta, indent=2))
        lora._load_adapter.cache_clear()
        job.status, job.phase = "completed", "Done"
    except lora.Cancelled:
        job.status, job.phase = "cancelled", "Cancelled"
    except Exception as e:  # noqa: BLE001
        job.status, job.phase, job.error = "failed", "Failed", str(e)
    finally:
        job.finished = time.time()
        lora._train_lock.release()


def start_job(name: str, base_model: str, pairs: list[dict], params: dict) -> lora.Job:
    if not lora._train_lock.acquire(blocking=False):
        raise RuntimeError("A training job is already running; wait for it or cancel it")
    train, evals = split_by_prompt(pairs)
    job = lora.Job(name=name, base_model=base_model, params={**params, "method": "preference"}, owner=user_scope())
    lora.JOBS[job.id] = job
    threading.Thread(target=contextvars.copy_context().run, args=(_run, job, train, evals), daemon=True).start()
    return job
