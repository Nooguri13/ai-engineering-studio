"""Schema-constrained decoding: the program writes the JSON skeleton, the model only fills the values.

Keys, brackets and commas come from the schema; enums and booleans are picked by comparing the model's
log-probabilities of each allowed option; numbers may only use digit tokens; strings stop at their closing
quote. Like Outlines or llama.cpp grammars, every output parses and matches the schema by construction,
so even a 0.5B model can't produce broken JSON (its values can still be wrong).
"""
import json
import math
import re
import time
from contextlib import contextmanager
from functools import lru_cache
from typing import Protocol

MAX_DEPTH = 5
MAX_ARRAY = 8
MAX_STRING = 200
_DIGIT_PATTERN = re.compile(r"\^?((?:\\d(?:\{\d{1,2}\})?|\[0-9\](?:\{\d{1,2}\})?|\\[.\-/:]|[A-Za-z :/.\-])+)\$?")


class Unsupported(ValueError):
    pass


class Scorer(Protocol):
    def choose(self, prefix: str, options: list[str]) -> int: ...

    def gen(self, prefix: str, kind: str, limit: int) -> str: ...


def digit_template(schema: dict) -> str | None:
    """'#' marks a digit: format date -> '####-##-##'; pattern ^\\d{2}:\\d{2}$ -> '##:##'."""
    if schema.get("format") == "date":
        return "####-##-##"
    p = schema.get("pattern")
    if not isinstance(p, str) or not (m := _DIGIT_PATTERN.fullmatch(p)) or "#" in p:
        return None
    out = ""
    for tok in re.findall(r"\\d(?:\{\d+\})?|\[0-9\](?:\{\d+\})?|\\.|.", m.group(1)):
        if tok.startswith(("\\d", "[0-9]")):
            n = re.search(r"\{(\d+)\}", tok)
            out += "#" * (int(n.group(1)) if n else 1)
        else:
            out += tok[-1]
    return out if "#" in out else None


def _types(s: dict) -> list[str]:
    t = s.get("type")
    if isinstance(t, str):
        return [t]
    if isinstance(t, list) and t:
        return list(t)
    return ["object"] if "properties" in s else ["array"] if "items" in s else ["string"]


def _starts(s: dict) -> list[tuple[str, str]]:
    """How a value of this schema can begin: (text, type) options to score."""
    if "const" in s:
        return [(json.dumps(s["const"]), "const")]
    if "enum" in s:
        return [(json.dumps(e, ensure_ascii=False), "enum") for e in s["enum"]]
    out = []
    for t in _types(s):
        out += {"string": [('"', t)], "object": [("{", t)], "array": [("[", t)], "null": [("null", t)],
                "boolean": [("true", t), ("false", t)]}.get(t, [(str(d), t) for d in range(10)] + [("-", t)])
    return out


def _bound(s: dict, inclusive: str, exclusive: str, tighter) -> tuple[float | None, bool]:
    """The tighter of an inclusive and an exclusive bound, as (value, is_exclusive)."""
    inc, exc = s.get(inclusive), s.get(exclusive)
    if exc is not None and (inc is None or tighter(exc, inc) or exc == inc):
        return exc, True
    return inc, False


def fit_bounds(v: float, s: dict, integer: bool) -> float:
    """Move v inside minimum/maximum/exclusiveMinimum/exclusiveMaximum (integers stay integers)."""
    lo, lo_x = _bound(s, "minimum", "exclusiveMinimum", lambda a, b: a > b)
    hi, hi_x = _bound(s, "maximum", "exclusiveMaximum", lambda a, b: a < b)
    if integer:
        lo_i = None if lo is None else math.floor(lo) + 1 if lo_x else math.ceil(lo)
        hi_i = None if hi is None else math.ceil(hi) - 1 if hi_x else math.floor(hi)
        if lo_i is not None and hi_i is not None and lo_i > hi_i:
            raise Unsupported(f"No integer satisfies the bounds {lo}..{hi}")
        v = int(v)
        if lo_i is not None and v < lo_i:
            v = lo_i
        if hi_i is not None and v > hi_i:
            v = hi_i
        return v
    if lo is not None and hi is not None and (lo > hi or lo == hi and (lo_x or hi_x)):
        raise Unsupported(f"No number satisfies the bounds {lo}..{hi}")
    step = 1.0 if lo is None or hi is None else min(1.0, (hi - lo) / 2)
    if lo is not None and (v < lo or lo_x and v == lo):
        v = lo + step if lo_x else lo
    if hi is not None and (v > hi or hi_x and v == hi):
        v = hi - step if hi_x else hi
    return v


class Decoder:
    def __init__(self, scorer: Scorer, out: str = ""):
        self.s, self.out, self.notes = scorer, out, []

    def value(self, s: dict, ind: int = 0):
        if not isinstance(s, dict) or s is True:
            raise Unsupported("Constrained decoding needs a schema object for every value")
        if ind > MAX_DEPTH:
            raise Unsupported(f"Constrained decoding supports nesting up to {MAX_DEPTH} levels")
        if bad := {"$ref", "anyOf", "oneOf", "allOf", "not", "if", "patternProperties"} & set(s):
            raise Unsupported(f"Constrained decoding doesn't support {', '.join(sorted(bad))}; use prompt + retries")
        if "const" in s or "enum" in s:
            opts = _starts(s)
            i = self.s.choose(self.out, [o for o, _ in opts])
            self.out += opts[i][0]
            return s["const"] if "const" in s else s["enum"][i]
        types = _types(s)
        t = types[0]
        if len(types) > 1:
            opts = _starts(s)
            i = self.s.choose(self.out, [o for o, _ in opts])
            t = opts[i][1]
            if t in ("null", "boolean"):
                self.out += opts[i][0]
                return None if t == "null" else opts[i][0] == "true"
        if t == "null":
            self.out += "null"
            return None
        if t == "boolean":
            i = self.s.choose(self.out, ["true", "false"])
            self.out += ["true", "false"][i]
            return i == 0
        if t == "string":
            return self._string(s)
        if t in ("integer", "number"):
            return self._number(s, t)
        if t == "array":
            return self._array(s, ind)
        if t == "object":
            return self._object(s, ind)
        raise Unsupported(f"Unknown type '{t}'")

    def _string(self, s: dict) -> str:
        self.out += '"'
        tpl = digit_template(s)
        limit = min(int(s.get("maxLength", MAX_STRING)), MAX_STRING)
        text = self.s.gen(self.out, "template:" + tpl, len(tpl)) if tpl else self.s.gen(self.out, "string", limit)
        text = text[:limit]
        if s.get("format") == "date":
            text = self._real_date(text)
        self.out = self.out[:-1] + json.dumps(text, ensure_ascii=False)
        return text

    def _real_date(self, text: str) -> str:
        """Digits alone can spell 2026-02-31; move month and day into range."""
        import calendar
        import datetime as dt

        try:
            dt.date.fromisoformat(text)
            return text
        except ValueError:
            y, m, d = (int(x) for x in text.split("-"))
            y, m = max(y, 1), min(max(m, 1), 12)
            fixed = f"{y:04d}-{m:02d}-{min(max(d, 1), calendar.monthrange(y, m)[1]):02d}"
            self.notes.append(f"repaired date {text} to {fixed}")
            return fixed

    def _number(self, s: dict, t: str):
        raw = self.s.gen(self.out, t, 16)
        try:
            v = int(raw) if t == "integer" else float(raw)
        except ValueError:
            v = 0
        fitted = fit_bounds(v, s, t == "integer")
        if fitted != v:
            self.notes.append(f"clamped {v} to {fitted}")
            v = fitted
        if t == "number" and float(v).is_integer():
            v = float(v)
        self.out += json.dumps(v)
        return v

    def _array(self, s: dict, ind: int) -> list:
        items = s.get("items", {"type": "string"})
        lo, hi = int(s.get("minItems", 0)), min(int(s.get("maxItems", MAX_ARRAY)), MAX_ARRAY)
        if lo > hi:
            raise Unsupported(f"Constrained decoding writes at most {MAX_ARRAY} array items; minItems is {lo}")
        self.out += "["
        vals: list = []
        while len(vals) < hi:
            if len(vals) >= lo:
                opts = ["]", ","] if vals else ["]"] + [o for o, _ in _starts(items)]
                if self.s.choose(self.out, opts) == 0:
                    break
            if vals:
                self.out += ", "
            vals.append(self.value(items, ind + 1))
        self.out += "]"
        return vals

    def _object(self, s: dict, ind: int) -> dict:
        props = s.get("properties", {})
        pad = "  " * (ind + 1)
        self.out += "{"
        obj = {}
        for i, (k, ps) in enumerate(props.items()):
            self.out += ("," if i else "") + "\n" + pad + json.dumps(k, ensure_ascii=False) + ": "
            obj[k] = self.value(ps, ind + 1)
        self.out += ("\n" + "  " * ind if props else "") + "}"
        return obj


@lru_cache(maxsize=2)
def _vocab(tok, size: int) -> dict:
    """Token texts and masks, sized to the model's logits (often padded beyond the tokenizer's length)."""
    import torch

    texts = tok.batch_decode([[i] for i in range(len(tok))]) + [""] * max(0, size - len(tok))
    texts = texts[:size]
    special = set(tok.all_special_ids)
    ban = torch.tensor([(not t or "\n" in t or "\\" in t or i in special) for i, t in enumerate(texts)])
    term = torch.tensor([bool(t) and t[0] in ",}] \n\t" for t in texts])
    digits = [i for i, t in enumerate(texts) if len(t) == 1 and t.isdigit()]
    return {"texts": texts, "ban": ban, "term": term, "digits": torch.tensor(digits)}


def _lcp(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def _loop_start(ids: list[int], max_period: int = 8) -> int | None:
    """If the tokens end with the same 1-8 token block twice in a row, return where the repeat begins."""
    for k in range(1, max_period + 1):
        if len(ids) >= 2 * k and ids[-k:] == ids[-2 * k:-k] and (k > 1 or len(ids) >= 3 and ids[-3] == ids[-1]):
            return len(ids) - k
    return None


class HFScorer:
    """Scores and generates with a local Hugging Face causal LM.

    One KV cache follows the text being built: each call crops it to the longest shared token prefix and runs only
    the new tokens, so the long prompt is processed once instead of once per field.
    """

    def __init__(self, tok, model, prompt: str):
        self.tok, self.model, self.prompt = tok, model, prompt
        self.v = _vocab(tok, model.get_output_embeddings().weight.shape[0])
        self.tokens = 0  # tokens run through the model
        self.generated = 0  # values the model chose: one per generated token or option choice
        self.eos = set(tok.all_special_ids)
        self.ids: list[int] = []
        self.cache = None

    def _enc(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def _crop(self, n: int) -> None:
        if self.cache is not None and n < len(self.ids):
            self.cache.crop(n - len(self.ids))  # transformers 5: negative = tokens to drop
        self.ids = self.ids[:n]

    def _extend(self, ids: list[int]):
        """Make the cache hold `ids`; return log-probs for every newly run position."""
        import torch

        n = min(_lcp(self.ids, ids), len(ids) - 1)  # rerun at least the last token to get its logits
        self._crop(n)
        new = ids[n:]
        self.tokens += len(new)
        out = self.model(torch.tensor([new]), cache=self.cache, use_cache=True)
        self.cache, self.ids = out.cache, list(ids)
        return torch.log_softmax(out.logits[0].float(), -1)

    def choose(self, prefix: str, options: list[str]) -> int:
        if len(options) == 1:
            return 0
        seqs = [self._enc(self.prompt + prefix + o) for o in options]
        base = self._enc(self.prompt + prefix)
        c = max(1, min(min(_lcp(base, q) for q in seqs), min(len(q) for q in seqs) - 1))
        first = self._extend(seqs[0][:c])[-1]
        scores = []
        for q in seqs:
            tail = q[c:]
            score = first[tail[0]].item()
            if len(tail) > 1:
                lp = self._extend(q[:-1])
                score += sum(lp[j, tail[j + 1]].item() for j in range(len(tail) - 1))
                self._crop(c)
            scores.append(score)
        self.generated += 1
        return max(range(len(options)), key=scores.__getitem__)

    def gen(self, prefix: str, kind: str, limit: int) -> str:
        logits = self._extend(self._enc(self.prompt + prefix))[-1]

        def feed(ids):
            nonlocal logits
            self.generated += 1
            logits = self._extend(self.ids + ids)[-1]

        if kind.startswith("template:"):
            text = ""
            for ch in kind.split(":", 1)[1]:
                if ch == "#":
                    tid = int(self.v["digits"][logits[self.v["digits"]].argmax()])
                    text += self.v["texts"][tid]
                    feed([tid])
                else:
                    text += ch
                    feed(self._enc(ch))
            return text
        if kind == "string":
            ids: list[int] = []
            text = ""
            for _ in range(limit):
                tid = int(logits.masked_fill(self.v["ban"], float("-inf")).argmax())
                if tid in self.eos:
                    break
                ids.append(tid)
                text = self.tok.decode(ids)
                if '"' in text or len(text) >= limit:
                    break
                if (cut := _loop_start(ids)) is not None:  # greedy decoding got stuck repeating itself
                    text = self.tok.decode(ids[:cut]).rstrip(" ,;")
                    break
                feed([tid])
            return text.split('"')[0].rstrip("\ufffd").strip()
        pat = re.compile(r"-?\d*" if kind == "integer" else r"-?\d*\.?\d*")
        text = ""
        for _ in range(limit):
            pick = None
            for tid in logits.topk(64).indices.tolist():
                if self.v["term"][tid]:
                    if re.search(r"\d", text):
                        break
                    continue
                piece = self.v["texts"][tid]
                if piece and pat.fullmatch(text + piece):
                    pick = tid
                    break
            if pick is None and not re.search(r"\d", text):
                pick = int(self.v["digits"][logits[self.v["digits"]].argmax()])
            if pick is None:
                break
            text += self.v["texts"][pick]
            feed([pick])
        return text.rstrip(".") if re.search(r"\d", text) else "0"


@contextmanager
def local_scorer(messages: list[dict], feature: str):
    """Yield an HFScorer for the local chat model, holding its lock, a quota slot, and logging usage."""
    import torch

    from app.config import get_settings
    from app.core.auth import quota_slot
    from app.core.storage import log_usage
    from app.providers.llm import _LocalHF

    s = get_settings()
    if not s.enable_local_llm:
        raise Unsupported("Constrained decoding runs on the local model, which is disabled (ENABLE_LOCAL_LLM=false)")
    with quota_slot():
        lm = _LocalHF.get(s.local_chat_model)
        prompt = lm.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        start = time.perf_counter()
        scorer = None
        try:
            with lm.lock, torch.no_grad():
                scorer = HFScorer(lm.tok, lm.model, prompt)
                yield scorer
        finally:  # log the work even when decoding fails midway, so it still counts toward the daily quota
            if scorer is not None:
                ran = bool(scorer.tokens)  # fixed values (const, one-option enum) or early rejections cost nothing
                n_in = len(lm.tok(prompt).input_ids) if ran else 0  # repeated prefix passes are in scorer.tokens
                latency = (time.perf_counter() - start) * 1000
                scorer.usage = {"model": f"local:{s.local_chat_model}", "provider": "local", "input_tokens": n_in,
                                "output_tokens": scorer.generated, "cost_usd": 0.0, "latency_ms": round(latency, 1)}
                if ran:
                    log_usage(feature, s.local_chat_model, "huggingface", n_in, scorer.generated, 0.0, latency)

