"""Token counting and price estimation for LLM / embedding / audio calls."""
from dataclasses import dataclass

import tiktoken

# USD per 1M tokens (input, output). Local/open-source models cost $0 in API fees.
PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "o4-mini": {"input": 1.10, "output": 4.40},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku": {"input": 0.80, "output": 4.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "llama-3.1-70b (Groq)": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b (Groq)": {"input": 0.05, "output": 0.08},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
}
# USD per generated image (1024x1024, standard quality)
IMAGE_PRICING = {"gpt-image-1-mini": 0.005}  # low quality, 1024x1024
IMAGE_PROMPT_PRICE_PER_TOKEN = 2.0 / 1_000_000  # gpt-image-1-mini text input
# Per-unit audio pricing
AUDIO_PRICING = {
    "whisper-1": {"per_minute": 0.006},
    "tts-1": {"per_1k_chars": 0.015},
}

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text or ""))


@dataclass
class CostEstimate:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def price_for(model: str) -> dict[str, float]:
    if model in PRICING:
        return PRICING[model]
    for key, val in PRICING.items():
        if model.startswith(key):
            return val
    return {"input": 0.0, "output": 0.0}


def estimate_cost(model: str, input_tokens: int, output_tokens: int = 0) -> CostEstimate:
    p = price_for(model)
    cost = input_tokens / 1e6 * p["input"] + output_tokens / 1e6 * p["output"]
    return CostEstimate(model, input_tokens, output_tokens, round(cost, 8))


def project_monthly(model: str, requests_per_day: int, avg_in: int, avg_out: int) -> dict:
    per_req = estimate_cost(model, avg_in, avg_out).cost_usd
    return {
        "model": model,
        "cost_per_request": per_req,
        "daily": round(per_req * requests_per_day, 4),
        "monthly": round(per_req * requests_per_day * 30, 2),
        "yearly": round(per_req * requests_per_day * 365, 2),
    }
