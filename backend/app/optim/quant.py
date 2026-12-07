"""Quantization primitives: int8 dynamic (PyTorch / ONNX Runtime), simulated int4 weight-only, size accounting."""
import copy
import io

import torch


def int8_dynamic(model: torch.nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> torch.nn.Module:
    """Weights stored as int8; activations quantized on the fly per batch. No calibration data needed."""
    names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in skip)}
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), names, dtype=torch.qint8)


def int4_weight_only(model: torch.nn.Module, group: int = 32, skip: tuple[str, ...] = ("lm_head",)) -> torch.nn.Module:
    """Simulated 4-bit (GPTQ/AWQ-style storage, round-to-nearest): each group of `group` input weights shares one
    scale, values are rounded to 16 levels and dequantized back. Accuracy impact is real; speed is not (CPU kernels
    for int4 matmul need a GPU or llama.cpp-style runtimes)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and not any(s in name for s in skip) and mod.in_features % group == 0:
                w = mod.weight.data.float()
                g = w.reshape(w.shape[0], -1, group)
                scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
                mod.weight.data = ((g / scale).round().clamp(-8, 7) * scale).reshape_as(w).to(mod.weight.dtype)
    return m


def state_dict_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def int4_size_mb(model: torch.nn.Module, group: int = 32, skip: tuple[str, ...] = ("lm_head",)) -> float:
    """Storage if int4 weights were packed two per byte plus one fp16 scale per group; everything else stays fp32."""
    seen, total = set(), 0.0
    quantized = {id(mod.weight) for name, mod in model.named_modules()
                 if isinstance(mod, torch.nn.Linear) and not any(s in name for s in skip) and mod.in_features % group == 0}
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel() * 0.5 + p.numel() / group * 2 if id(p) in quantized else p.numel() * 4
    return total / 1e6


def memory_estimate(params_b: float, bits: int, context: int = 4096, layers: int = 32, kv_heads: int = 8,
                    head_dim: int = 128, batch: int = 1, kv_bits: int = 16) -> dict:
    """Serving memory = weights + KV cache (2 tensors x layers x kv_heads x head_dim per token) + ~10% overhead."""
    weights = params_b * 1e9 * bits / 8 / 1e9
    kv = 2 * layers * kv_heads * head_dim * context * batch * kv_bits / 8 / 1e9
    return {"weights_gb": round(weights, 2), "kv_cache_gb": round(kv, 2), "total_gb": round((weights + kv) * 1.1, 2)}
