"""Structured outputs and function calling with four strategies, plus scoring against gold answers.

- prompt: schema in the prompt, parse the reply once.
- retry: on parse/validation errors, send the errors back and ask for a corrected reply.
- native: OpenAI json_schema (strict) / tools API, or JSON mode on an OpenAI-compatible server.
- constrained: local model, schema-constrained decoding (always valid).
"""
import copy
import json
import re
import time

from app.core.auth import quota_slot
from app.core.costs import estimate_cost
from app.core.storage import log_usage
from app.providers.llm import _openai_client, chat
from app.structured import presets
from app.structured.constrained import Decoder, local_scorer
from app.structured.jsonfix import (
    ParseError,
    check_schema,
    check_text,
    extract_json,
    validate,
)

STRATEGIES = {
    "prompt": "Schema in the prompt; parse the reply once",
    "retry": "Validate; feed errors back and retry",
    "native": "Provider-enforced: OpenAI strict json_schema / tools, or JSON mode",
    "constrained": "Local model; the decoder only allows schema-valid tokens",
}
SYSTEM = ("You extract structured data from the user's text. Reply with only one JSON value that matches the "
          "JSON Schema below: no prose, no Markdown. Use null when the text doesn't say.")


def _add(total: dict, u: dict) -> None:
    for k in ("input_tokens", "output_tokens", "cost_usd", "latency_ms"):
        total[k] = round(total.get(k, 0) + u.get(k, 0), 8 if k == "cost_usd" else 1)
    total.setdefault("model", u.get("model"))


def strict_schema(s: dict) -> dict:
    """OpenAI strict mode: every object lists all keys as required (optional ones become nullable)."""
    s = copy.deepcopy(s)

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                req = set(node.get("required", []))
                for k, ps in node.get("properties", {}).items():
                    if k not in req and isinstance(ps, dict):
                        t = ps.get("type")
                        if isinstance(t, str):
                            ps["type"] = [t, "null"]
                        if "enum" in ps and None not in ps["enum"]:
                            ps["enum"] = [*ps["enum"], None]
                node["required"] = list(node.get("properties", {}))
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(s)
    return s


def drop_strict_nulls(value, schema: dict, path: str = "$", dropped: list | None = None) -> list[str]:
    """Undo strict_schema: remove nulls it allowed only as a stand-in for an omitted optional key."""
    dropped = [] if dropped is None else dropped
    if isinstance(value, dict) and isinstance(schema, dict):
        req, props = set(schema.get("required", [])), schema.get("properties", {})
        for k in list(value):
            ps = props.get(k)
            if not isinstance(ps, dict):
                continue
            t = ps.get("type")
            nullable = t == "null" or (isinstance(t, list) and "null" in t) or None in ps.get("enum", [])
            if value[k] is None and k not in req and not nullable:
                del value[k]
                dropped.append(f"{path}.{k}")
            else:
                drop_strict_nulls(value[k], ps, f"{path}.{k}", dropped)
    elif isinstance(value, list) and isinstance(schema, dict) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value):
            drop_strict_nulls(v, schema["items"], f"{path}[{i}]", dropped)
    return dropped


def _native_call(messages: list[dict], model: str, feature: str, **kwargs):
    provider, _, name = model.partition(":")
    if provider not in ("openai", "oss"):
        raise ValueError("Native structured output needs an OpenAI or OpenAI-compatible model")
    import openai

    with quota_slot():
        t = time.perf_counter()
        try:
            resp = _openai_client(provider).chat.completions.create(model=name, messages=messages, temperature=0, **kwargs)
        except openai.BadRequestError as e:
            raise ValueError(f"The provider rejected the request: {e.message}") from e
        latency = (time.perf_counter() - t) * 1000
    u = resp.usage
    n_in, n_out = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
    cost = estimate_cost(name, n_in, n_out).cost_usd if provider == "openai" else 0.0
    log_usage(feature, name, provider, n_in, n_out, cost, latency)
    return resp.choices[0].message, {"model": model, "input_tokens": n_in, "output_tokens": n_out, "cost_usd": cost,
                                     "latency_ms": round(latency, 1)}


def feedback(errors: list[dict]) -> str:
    lines = "\n".join(f"- {e['path']}: {e['message']}" for e in errors)
    return f"Your reply failed JSON Schema validation:\n{lines}\nReply again with only the corrected JSON."


def run_schema(schema: dict, text: str, model: str, strategy: str = "retry", max_retries: int = 2,
               system: str | None = None) -> dict:
    check_schema(schema)
    msgs = [{"role": "system", "content": f"{system or SYSTEM}\n\nJSON Schema:\n{json.dumps(schema)}"},
            {"role": "user", "content": text}]
    attempts, total = [], {}
    if strategy == "constrained":
        if not model.startswith("local:"):
            raise ValueError("Constrained decoding runs on the local Hugging Face model; pick a local: model")
        with local_scorer(msgs, "structured-output") as sc:
            dec = Decoder(sc)
            dec.value(schema)
        attempts.append({**check_text(dec.out, schema), "raw": dec.out, "notes": dec.notes, "latency_ms": sc.usage["latency_ms"]})
        _add(total, sc.usage)
    elif strategy == "native":
        fmt = ({"type": "json_schema", "json_schema": {"name": "output", "schema": strict_schema(schema), "strict": True}}
               if model.startswith("openai:") else {"type": "json_object"})
        msg, u = _native_call(msgs, model, "structured-output", response_format=fmt, max_tokens=1024)
        raw = msg.content or getattr(msg, "refusal", None) or ""
        rep = check_text(raw, schema)
        if rep["parsed"] and model.startswith("openai:") and (dropped := drop_strict_nulls(rep["value"], schema)):
            rep = {**rep, "errors": validate(rep["value"], schema),
                   "repairs": [*rep["repairs"], "dropped strict-mode nulls for omitted keys: " + ", ".join(dropped)]}
            rep["valid"] = not rep["errors"]
        attempts.append({**rep, "raw": raw, "latency_ms": u["latency_ms"]})
        _add(total, u)
    elif strategy in ("prompt", "retry"):
        for _ in range(1 + (max_retries if strategy == "retry" else 0)):
            res = chat(msgs, model, temperature=0, max_tokens=768, feature="structured-output")
            rep = check_text(res.text, schema)
            attempts.append({**rep, "raw": res.text, "latency_ms": res.latency_ms})
            _add(total, res.dict())
            if rep["valid"]:
                break
            msgs = msgs + [{"role": "assistant", "content": res.text}, {"role": "user", "content": feedback(rep["errors"])}]
    else:
        raise ValueError(f"Unknown strategy '{strategy}'")
    last = attempts[-1]
    return {"strategy": strategy, "model": model, "value": last["value"], "valid": last["valid"], "parsed": last["parsed"],
            "retries": len(attempts) - 1, "attempts": attempts, "usage": total}


# ---------- scoring ----------

def _norm(v) -> str:
    return re.sub(r"[\s.,]+$", "", str(v).casefold().strip())


def match(pred, gold) -> bool:
    if isinstance(gold, dict) and set(gold) == {"contains"}:
        return isinstance(pred, str) and gold["contains"] in pred.casefold()
    if gold is None:
        return pred is None or pred == ""
    if isinstance(gold, bool):
        return pred is gold
    if isinstance(gold, (int, float)):
        return isinstance(pred, (int, float)) and not isinstance(pred, bool) and abs(pred - gold) <= 0.01 * max(1, abs(gold))
    if isinstance(gold, str):
        if not isinstance(pred, str):
            return False
        p, g = _norm(pred), _norm(gold)
        return p == g or (len(g) >= 4 and len(p) >= 3 and (g in p or p in g))
    if isinstance(gold, dict):
        return isinstance(pred, dict) and all(match(pred.get(k), v) for k, v in gold.items())
    if isinstance(gold, list):
        return isinstance(pred, list) and len(pred) == len(gold) and all(any(match(p, g) for p in pred) for g in gold)
    return pred == gold


def field_accuracy(value, gold: dict) -> dict:
    fields = {k: isinstance(value, dict) and match(value.get(k), g) for k, g in gold.items()}
    return {"score": round(sum(fields.values()) / len(fields), 4) if fields else 0.0, "fields": fields}


# ---------- function calling ----------

def _tool_list() -> str:
    lines = []
    for t in presets.TOOLS:
        args = ", ".join(f"{k}: {('|'.join(map(json.dumps, p['enum'])) if 'enum' in p else p['type'])}"
                         for k, p in t["parameters"]["properties"].items())
        lines.append(f"- {t['name']}({args}): {t['description']}")
    return "\n".join(lines)


TOOL_SYSTEM = ("You answer questions by calling tools. Tools:\n{tools}\n\nTo call a tool, reply with only JSON: "
               '{{"tool": "<name>", "arguments": {{...}}}}. Call one tool at a time. When the tool results answer the '
               'question, reply {{"tool": "final_answer", "arguments": {{"answer": "<your answer>"}}}}.')


def _execute(name: str, args, trace: list) -> dict:
    tool = presets.TOOL_BY_NAME.get(name)
    errors = [{"path": "$", "message": f"Unknown tool '{name}'"}] if tool is None else validate(args, tool["parameters"])
    trace.append({"type": "call", "tool": name, "arguments": args, "valid": not errors, "errors": errors})
    if errors:
        return {"error": "; ".join(f"{e['path']}: {e['message']}" for e in errors)}
    try:
        result = presets.run_tool(name, args)
    except Exception as e:  # noqa: BLE001  tool failures go back to the model
        result = {"error": str(e)}
    trace.append({"type": "result", "tool": name, "result": result})
    return result


FINAL_RE = re.compile(r'"tool"\s*:\s*"final_answer".*?"answer"\s*:\s*"((?:[^"\\]|\\.)*)', re.DOTALL)
CONTINUE = ("Tool result: {result}\nIf this result answers the question, reply now with "
            '{{"tool": "final_answer", "arguments": {{"answer": "..."}}}}. Only call another tool if the question '
            "still needs more information.")


def _unwrap_final(text: str) -> str:
    """Small models sometimes answer in the call format, or cut it off; keep only the answer text."""
    m = FINAL_RE.search(text)
    return m.group(1).replace('\\"', '"').strip() if m else text


def _finish(msgs: list[dict], model: str, total: dict) -> str:
    plain = [{"role": "system", "content": "Answer the user's question using the tool results. Reply in plain text."},
             *[m for m in msgs if m["role"] != "system"],
             {"role": "user", "content": "Using the tool results above, answer the original question in one or two "
                                         "sentences."}]
    res = chat(plain, model, temperature=0, max_tokens=200, feature="function-calling")
    _add(total, res.dict())
    return _unwrap_final(res.text)


def run_tools(prompt: str, model: str, strategy: str = "prompt", max_steps: int = 4) -> dict:
    trace, total, answer = [], {}, None
    msgs = [{"role": "system", "content": TOOL_SYSTEM.format(tools=_tool_list())}, {"role": "user", "content": prompt}]
    if strategy == "native":
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["parameters"], "strict": model.startswith("openai:")}}
                 for t in presets.TOOLS]
        msgs = [{"role": "system", "content": "Use the tools to answer. Be concise."}, {"role": "user", "content": prompt}]
        for _ in range(max_steps):
            msg, u = _native_call(msgs, model, "function-calling", tools=tools, max_tokens=400)
            _add(total, u)
            if not msg.tool_calls:
                answer = msg.content or ""
                break
            msgs.append({"role": "assistant", "content": msg.content, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls]})
            for c in msg.tool_calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args, result = c.function.arguments, {"error": f"arguments are not JSON: {e.msg}"}
                    trace.append({"type": "call", "tool": c.function.name, "arguments": args, "valid": False,
                                  "errors": [{"path": "$", "message": result["error"]}]})
                else:
                    result = _execute(c.function.name, args, trace)
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
        if answer is None:
            answer = _finish(msgs, model, total)
    elif strategy in ("prompt", "constrained"):
        if strategy == "constrained" and not model.startswith("local:"):
            raise ValueError("Constrained decoding runs on the local Hugging Face model; pick a local: model")
        names = [t["name"] for t in presets.TOOLS] + ["final_answer"]
        seen = set()
        for _ in range(max_steps):
            if strategy == "constrained":
                with local_scorer(msgs, "function-calling") as sc:
                    dec = Decoder(sc, '{"tool": ')
                    opts = [json.dumps(n) for n in names]
                    name = names[sc.choose(dec.out, opts)]
                    dec.out += json.dumps(name)
                    args = {}
                    if name != "final_answer":
                        dec.out += ', "arguments": '
                        args = dec.value(presets.TOOL_BY_NAME[name]["parameters"], 1)
                    dec.out += "}"
                _add(total, sc.usage)
                raw = dec.out
            else:
                res = chat(msgs, model, temperature=0, max_tokens=300, feature="function-calling")
                _add(total, res.dict())
                raw = res.text
                try:
                    call = extract_json(raw)[0]
                except ParseError:
                    call = None
                if not isinstance(call, dict) or "tool" not in call:
                    answer = _unwrap_final(raw)  # plain text: the model chose to answer directly
                    break
                name, args = str(call["tool"]), call.get("arguments", {})
                if name == "final_answer":
                    answer = str(args.get("answer", "")) if isinstance(args, dict) else str(args)
                    break
            if name == "final_answer":
                break
            key = json.dumps([name, args], sort_keys=True, default=str)
            if key in seen:  # small models loop on the same call; answer with what we have
                trace.append({"type": "note", "text": f"Repeated call to {name}; stopping"})
                break
            seen.add(key)
            result = _execute(name, args, trace)
            msgs = msgs + [{"role": "assistant", "content": raw},
                           {"role": "user", "content": CONTINUE.format(result=json.dumps(result))}]
        if answer is None:
            answer = _finish(msgs, model, total)
    else:
        raise ValueError(f"Unknown strategy '{strategy}'")
    trace.append({"type": "final", "text": answer})
    return {"strategy": strategy, "model": model, "answer": answer, "trace": trace, "usage": total}


def score_tools(run: dict, case: dict) -> dict:
    calls = [t for t in run["trace"] if t["type"] == "call"]
    right = [c for c in calls if c["tool"] == case["tool"]]
    text = re.sub(r"(?<=\d),(?=\d{3})", "", run["answer"] or "")
    return {
        "tool_ok": bool(right),
        "args_ok": any(c["valid"] and isinstance(c["arguments"], dict)
                       and all(match(c["arguments"].get(k), v) for k, v in case["args"].items()) for c in right),
        "valid_calls": sum(c["valid"] for c in calls), "calls": len(calls),
        "answer_ok": all(a.casefold() in text.casefold() for a in case["answer"]),
    }
