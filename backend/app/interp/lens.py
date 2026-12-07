"""Look inside a small causal LM: attention patterns, head roles and the logit lens."""
import threading
from functools import lru_cache

import numpy as np
import torch

MODELS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "SmolLM2 135M: 30 layers × 9 heads",
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5 0.5B: 24 layers × 14 heads",
}
MAX_TOKENS = 48
_lock = threading.Lock()  # one forward pass at a time; the models are shared


@lru_cache(maxsize=2)
def load(name: str):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="eager").eval()
    return tok, model


def _ids(tok, text: str) -> list[int]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("Text has no tokens")
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"Text is {len(ids)} tokens; the limit is {MAX_TOKENS}")
    return ids


def _pieces(tok, ids: list[int]) -> list[str]:
    return [tok.decode([i]) for i in ids]


def _forward(model, ids: list[int]):
    with _lock, torch.inference_mode():
        return model(torch.tensor([ids]), output_attentions=True, output_hidden_states=True)


def head_stats(att: np.ndarray) -> dict:
    """Per (layer, head) scores that hint at a head's job. att: (layers, heads, T, T)."""
    T = att.shape[-1]
    if T < 2:
        z = np.zeros(att.shape[:2])
        return {"previous_token": z.round(3).tolist(), "first_token": z.round(3).tolist(), "entropy": z.round(3).tolist()}
    rows = np.arange(1, T)
    prev = att[:, :, rows, rows - 1].mean(-1)
    first = att[:, :, rows, 0].mean(-1)
    p = np.clip(att[:, :, rows, :], 1e-12, 1)
    ent = -(p * np.log(p)).sum(-1) / np.log(rows + 1)[None, None, :]  # 0 = one-hot, 1 = uniform over the visible tokens
    return {"previous_token": prev.round(3).tolist(), "first_token": first.round(3).tolist(),
            "entropy": ent.mean(-1).round(3).tolist()}


def attention(tok, model, text: str, layer: int) -> dict:
    ids = _ids(tok, text)
    out = _forward(model, ids)
    att = torch.stack(out.attentions)[:, 0].float().numpy()  # (layers, heads, T, T)
    if not 0 <= layer < att.shape[0]:
        raise ValueError(f"Layer must be between 0 and {att.shape[0] - 1}")
    return {"tokens": _pieces(tok, ids), "layers": att.shape[0], "heads": att.shape[1], "layer": layer,
            "attention": att[layer].round(3).tolist(), "mean": att[layer].mean(0).round(3).tolist(),
            "stats": head_stats(att)}


def induction(tok, model, length: int = 24, seed: int = 0) -> dict:
    """Random tokens repeated twice. An induction head, at a token in the second copy, attends to the token
    that followed that token's first occurrence (and so predicts what comes next)."""
    rng = np.random.default_rng(seed)
    vocab = model.config.vocab_size
    seq = rng.integers(1000 if vocab > 2000 else 1, min(vocab, 20000), size=length).tolist()
    ids = seq + seq
    out = _forward(model, ids)
    att = torch.stack(out.attentions)[:, 0].float().numpy()
    q = np.arange(length, 2 * length)
    score = att[:, :, q, q - length + 1].mean(-1)
    logits = out.logits[0, length - 1:-1].float()
    copy_acc = float((logits.argmax(-1) == torch.tensor(ids[length:])).float().mean())
    best = np.unravel_index(int(score.argmax()), score.shape)
    return {"length": length, "score": score.round(3).tolist(), "best": {"layer": int(best[0]), "head": int(best[1]),
            "score": round(float(score[best]), 3)}, "copy_accuracy": round(copy_acc, 3),
            "tokens": _pieces(tok, ids)}


def logit_lens(tok, model, text: str, k: int = 5) -> dict:
    """Decode every layer's residual stream with the final norm + unembedding, as if the model stopped there."""
    ids = _ids(tok, text)
    out = _forward(model, ids)
    hs = out.hidden_states  # embeddings + one per layer; the last one already has the final norm applied
    norm, head = model.model.norm, model.lm_head
    final = out.logits[0].float().softmax(-1)
    final_top = final.argmax(-1)
    grid, ranks, last = [], [], []
    with torch.inference_mode():
        for i, h in enumerate(hs):
            h = h[0] if i == len(hs) - 1 else norm(h[0])
            p = head(h).float().softmax(-1)
            top_p, top_i = p.max(-1)
            grid.append([{"token": tok.decode([int(t)]), "p": round(float(v), 3)} for t, v in zip(top_i, top_p)])
            tgt = p.gather(-1, final_top[:, None])[:, 0]
            ranks.append({"p": [round(float(v), 3) for v in tgt],
                          "rank": [int(v) for v in (p > tgt[:, None]).sum(-1)]})
            tp, ti = p[-1].topk(k)
            last.append([{"token": tok.decode([int(t)]), "p": round(float(v), 3)} for t, v in zip(ti, tp)])
    # First layer from which the final prediction stays top-1.
    settle = []
    for pos in range(len(ids)):
        layer = len(hs) - 1
        while layer > 0 and ranks[layer - 1]["rank"][pos] == 0:
            layer -= 1
        settle.append(layer)
    return {"tokens": _pieces(tok, ids), "layers": len(hs) - 1, "grid": grid, "target": ranks,
            "predicted": [tok.decode([int(t)]) for t in final_top], "last": last, "settles_at": settle}
