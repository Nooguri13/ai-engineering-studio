"""Unified LLM gateway: OpenAI, any OpenAI-compatible open-source API, or local Hugging Face models."""
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from app.config import get_settings
from app.core.costs import count_tokens, estimate_cost
from app.core.auth import quota_slot
from app.core.storage import log_usage


@dataclass
class ModelInfo:
    id: str
    provider: str
    name: str
    description: str


@dataclass
class ChatResult:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float

    def dict(self):
        return asdict(self)


OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1-nano"]


def list_models() -> list[ModelInfo]:
    s = get_settings()
    models: list[ModelInfo] = []
    if s.openai_api_key:
        for m in OPENAI_MODELS:
            models.append(ModelInfo(f"openai:{m}", "openai", m, "OpenAI hosted model"))
    if s.oss_api_base_url:
        models.append(ModelInfo(f"oss:{s.oss_chat_model}", "oss-api", s.oss_chat_model,
                                f"Open-source model via OpenAI-compatible API ({s.oss_api_base_url})"))
    if s.enable_local_llm:
        models.append(ModelInfo(f"local:{s.local_chat_model}", "huggingface", s.local_chat_model,
                                "Local Hugging Face pre-trained model on CPU (free)"))
    models.append(ModelInfo("echo:extractive", "builtin", "extractive",
                            "Zero-dependency fallback that answers by quoting retrieved context"))
    return models


def default_model() -> str:
    return list_models()[0].id


def _messages_tokens(messages: list[dict]) -> int:
    return sum(count_tokens(m["content"]) + 4 for m in messages)


class _LocalHF:
    _instance = None
    _init_lock = threading.Lock()

    def __init__(self, name: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto")
        self.model.eval()
        self.lock = threading.Lock()

    @classmethod
    def get(cls, name: str) -> "_LocalHF":
        with cls._init_lock:
            if cls._instance is None or cls._instance.name != name:
                cls._instance = cls(name)
        return cls._instance

    def stream(self, messages: list[dict], temperature: float, max_tokens: int,
               stop_event: threading.Event | None = None) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_tokens,
                      do_sample=temperature > 0, pad_token_id=self.tok.eos_token_id)
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=0.9)
        if stop_event is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class _Stop(StoppingCriteria):
                def __call__(self, input_ids, scores, **_):
                    return torch.full((input_ids.shape[0],), stop_event.is_set(), dtype=torch.bool)

            kwargs["stopping_criteria"] = StoppingCriteriaList([_Stop()])

        error: list[BaseException] = []

        def run():
            try:
                with self.lock, torch.no_grad():
                    self.model.generate(**kwargs)
            except BaseException as e:  # noqa: BLE001
                error.append(e)
                streamer.end()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        yield from streamer
        t.join()
        if error:
            raise error[0]


def _extractive(messages: list[dict]) -> Iterator[str]:
    """Builtin fallback: returns the most relevant context lines (no generation)."""
    user = messages[-1]["content"]
    if "Context:" in user:
        ctx = user.split("Context:", 1)[1].split("Question:", 1)[0].strip()
        snippet = ctx[:900]
        yield "Based on the retrieved documents:\n\n" + snippet
    else:
        yield ("echo:extractive is a no-LLM fallback: it only returns retrieved document text, so it cannot "
               "answer free-form prompts. Pick a generative model (local, OpenAI or an open-source API).")


def _openai_client(provider: str):
    from openai import OpenAI

    s = get_settings()
    if provider == "openai":
        return OpenAI(api_key=s.openai_api_key)
    return OpenAI(base_url=s.oss_api_base_url, api_key=s.oss_api_key or "not-needed")


def stream_chat(messages: list[dict], model_id: str | None = None, temperature: float = 0.3,
                max_tokens: int = 512, feature: str = "chat", usage: dict | None = None,
                stop_event: threading.Event | None = None) -> Iterator[str]:
    """Yields text chunks. After exhaustion, `usage` (if provided) is filled with cost/latency stats.
    Setting `stop_event` ends generation early (used for voice barge-in)."""
    s = get_settings()
    model_id = model_id or default_model()
    provider, _, name = model_id.partition(":")
    with quota_slot():
        start = time.perf_counter()
        out: list[str] = []

    if provider in ("openai", "oss"):
        client = _openai_client(provider)
        stream = client.chat.completions.create(model=name, messages=messages, temperature=temperature,
                                                max_tokens=max_tokens, stream=True)
        for chunk in stream:
            if stop_event is not None and stop_event.is_set():
                stream.close()
                break
            if chunk.choices and chunk.choices[0].delta.content:
                out.append(chunk.choices[0].delta.content)
                yield out[-1]
    elif provider == "local":
        if not s.enable_local_llm:
            raise ValueError("Local models are disabled (ENABLE_LOCAL_LLM=false)")
        for piece in _LocalHF.get(name or s.local_chat_model).stream(messages, temperature, max_tokens, stop_event):
        if name and name != s.local_chat_model:  # never download arbitrary Hub models on request
            raise ValueError(f"Unknown local model '{name}'; set LOCAL_CHAT_MODEL to use it")
            if piece:
        if provider in ("openai", "oss"):
            client = _openai_client(provider)
            stream = client.chat.completions.create(model=name, messages=messages, temperature=temperature,
                                                    max_tokens=max_tokens, stream=True)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    out.append(chunk.choices[0].delta.content)
                    yield out[-1]
        elif provider == "local":
            if not s.enable_local_llm:
                raise ValueError("Local models are disabled (ENABLE_LOCAL_LLM=false)")
            for piece in _LocalHF.get(name or s.local_chat_model).stream(messages, temperature, max_tokens):
                if piece:
                    out.append(piece)
                    yield piece
        else:
            for piece in _extractive(messages):
                out.append(piece)
                yield piece

        latency = (time.perf_counter() - start) * 1000
        in_tok, out_tok = _messages_tokens(messages), count_tokens("".join(out))
        cost = estimate_cost(name, in_tok, out_tok).cost_usd if provider == "openai" else 0.0
        log_usage(feature, name, provider, in_tok, out_tok, cost, latency)
        if usage is not None:
            usage.update(model=model_id, provider=provider, input_tokens=in_tok, output_tokens=out_tok,
                         cost_usd=cost, latency_ms=round(latency, 1))


def chat(messages: list[dict], model_id: str | None = None, temperature: float = 0.3,
         max_tokens: int = 512, feature: str = "chat") -> ChatResult:
    usage: dict = {}
    text = "".join(stream_chat(messages, model_id, temperature, max_tokens, feature, usage))
    return ChatResult(text=text.strip(), model=usage["model"], provider=usage["provider"],
                      input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                      cost_usd=usage["cost_usd"], latency_ms=usage["latency_ms"])
