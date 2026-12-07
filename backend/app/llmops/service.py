"""The instrumented LLM call: resolve prompt version -> render -> cache lookup -> LLM -> cache store, all traced."""
from app.llmops import cache, prompts
from app.llmops.tracing import Trace
from app.providers.llm import chat, default_model


def run_prompt(name: str, values: dict, version: int | None = None, label: str | None = None,
               model: str | None = None, use_cache: bool = True, threshold: float = 0.92) -> dict:
    prompts.ensure_seed()
    trace = Trace("llm.prompt", prompt=name)
    try:
        with trace.span("prompt.resolve", label=label or ("production" if version is None else None)) as a:
            p = prompts.get_version(name, version, label)
            a["version"] = p["version"]
        model = model or p["model"] or default_model()
        temperature = p["temperature"] or 0.0
        with trace.span("prompt.render", variables=list(values)) as a:
            text = prompts.render(p["template"], values)
            a["chars"] = len(text)
        hit, ns = None, f"{name}@v{p['version']}"  # a label move must not serve the old version's answers
        if use_cache:
            with trace.span("cache.lookup", threshold=threshold) as a:
                hit = cache.lookup(text, model, temperature, threshold, ns)
                a.update({k: v for k, v in hit.items() if k not in ("response", "cached_prompt")})
            hit = hit if hit["hit"] else None
        if hit:
            answer, usage = hit["response"], {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        else:
            with trace.span("llm.generate", model=model, temperature=temperature) as a:
                r = chat([{"role": "user", "content": text}], model, temperature, max_tokens=256, feature="llmops")
                answer = r.text
                usage = {"cost_usd": r.cost_usd, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
                a.update(usage)
            if use_cache:
                with trace.span("cache.store"):
                    cache.store(text, model, temperature, answer, r.cost_usd, r.latency_ms, ns)
        trace.attrs.update(version=p["version"], model=model, cache=hit["kind"] if hit else "miss", **usage)
        t = trace.finish()
    except Exception:
        trace.finish("error")
        raise
    return {"answer": answer, "prompt_version": p["version"], "model": model, "cache": hit, "trace": t, **usage}
