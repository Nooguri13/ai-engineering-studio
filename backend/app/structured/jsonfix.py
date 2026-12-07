"""Lenient JSON extraction from model text, schema checks and readable validation errors."""
import json
import re

import regex
from jsonschema import Draft202012Validator, FormatChecker, validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

MAX_SCHEMA_CHARS = 20_000
_NESTED_QUANTIFIER = re.compile(r"\([^)]*[+*}][^)]*\)\s*[+*{]")  # e.g. (a+)+ : catastrophic backtracking


class ParseError(ValueError):
    pass


def check_schema(schema: dict) -> None:
    """Reject invalid schemas and regexes that could hang the validator (ReDoS)."""
    if len(json.dumps(schema)) > MAX_SCHEMA_CHARS:
        raise ValueError(f"Schema is larger than {MAX_SCHEMA_CHARS} characters")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as e:
        raise ValueError(f"Invalid JSON Schema: {e.message}") from e

    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                if key == "pattern" and isinstance(val, str):
                    _check_regex(val)
                elif key == "patternProperties" and isinstance(val, dict):
                    for p in val:
                        _check_regex(p)
                walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)


def _check_regex(p: str) -> None:
    if len(p) > 200 or _NESTED_QUANTIFIER.search(p) or re.search(r"\\\d", p):
        raise ValueError(f"Regex pattern '{p[:40]}' is too long or uses nested quantifiers/backreferences")


def _balanced(text: str, start: int) -> str | None:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def _outside_strings(text: str, fn) -> str:
    """Apply fn only to the parts of text that are not inside double-quoted JSON strings."""
    out, last = [], 0
    for m in _STRING.finditer(text):
        out += [fn(text[last:m.start()]), m.group()]
        last = m.end()
    return "".join([*out, fn(text[last:])])


def _python_literals(t: str) -> str:
    return re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r"\bNone\b", "null", t)))


def extract_json(text: str) -> tuple[object, list[str]]:
    """Find the JSON value in a model reply. Returns (value, repairs applied); raises ParseError."""
    body = text.strip()
    try:
        return json.loads(body), []  # already valid JSON, scalars included
    except json.JSONDecodeError:
        pass
    repairs = []
    if m := re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL):
        body = m.group(1).strip()
        repairs.append("removed Markdown code fence")
        try:
            return json.loads(body), repairs
        except json.JSONDecodeError:
            pass
    starts = [i for i in (body.find("{"), body.find("[")) if i >= 0]
    if not starts:
        raise ParseError("No JSON object found in the reply")
    start = min(starts)
    chunk = _balanced(body, start)
    if chunk is None:
        raise ParseError("The JSON is cut off (unbalanced brackets); the reply may have hit max tokens")
    if start > 0 or body[start + len(chunk):].strip():
        repairs.append("ignored text around the JSON")
    try:
        return json.loads(chunk), repairs
    except json.JSONDecodeError as first:
        fixed = chunk
        if '"' not in fixed and "'" in fixed:
            fixed = fixed.replace("'", '"')
            repairs.append("replaced single quotes")
        for name, fn in (("removed trailing comma", lambda t: re.sub(r",(\s*[}\]])", r"\1", t)),
                         ("converted Python literals", _python_literals)):
            new = _outside_strings(fixed, fn)
            if new != fixed:
                fixed = new
                repairs.append(name)
        try:
            return json.loads(fixed), repairs
        except json.JSONDecodeError:
            raise ParseError(f"Invalid JSON: {first.msg} at line {first.lineno} column {first.colno}") from first


def _path(parts) -> str:
    out = "$"
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else f".{p}"
    return out


REGEX_TIMEOUT_S = 0.2


class _SlowRegex(Exception):
    pass


def _search(pattern: str, text: str) -> bool:
    try:
        return regex.search(pattern, text, timeout=REGEX_TIMEOUT_S) is not None
    except TimeoutError as e:
        raise _SlowRegex(pattern) from e


def _pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string"):
        try:
            if not _search(pattern, instance):
                yield ValidationError(f"{instance!r} does not match {pattern!r}")
        except _SlowRegex:
            yield ValidationError(f"Pattern {pattern[:40]!r} took too long to match; simplify the regex")


def _pattern_properties(validator, patterns, instance, schema):
    if not validator.is_type(instance, "object"):
        return
    for pattern, sub in patterns.items():
        for k, v in instance.items():
            try:
                hit = _search(pattern, k)
            except _SlowRegex:
                yield ValidationError(f"Pattern {pattern[:40]!r} took too long to match; simplify the regex")
                return
            if hit:
                yield from validator.descend(v, sub, path=k, schema_path=pattern)


# Regexes run with a time limit (user schemas can hold patterns that backtrack forever), and $ref never leaves the
# schema: an empty registry has no retriever, so remote URLs are not fetched.
_Validator = validators.extend(Draft202012Validator, {"pattern": _pattern, "patternProperties": _pattern_properties})


def validate(value: object, schema: dict, limit: int = 20) -> list[dict]:
    v = _Validator(schema, format_checker=FormatChecker(), registry=Registry())
    try:
        errs = sorted(v.iter_errors(value), key=lambda e: list(map(str, e.absolute_path)))
    except Unresolvable as e:
        return [{"path": "$", "message": f"Can't resolve {getattr(e, 'ref', e)}; only references inside the schema are allowed"}]
    return [{"path": _path(e.absolute_path), "message": e.message[:300]} for e in errs[:limit]]


def check_text(text: str, schema: dict) -> dict:
    """Parse + validate in one step, for the playground's 'validate only' button and every model attempt."""
    try:
        value, repairs = extract_json(text)
    except ParseError as e:
        return {"parsed": False, "value": None, "repairs": [], "errors": [{"path": "$", "message": str(e)}], "valid": False}
    errors = validate(value, schema)
    return {"parsed": True, "value": value, "repairs": repairs, "errors": errors, "valid": not errors}
