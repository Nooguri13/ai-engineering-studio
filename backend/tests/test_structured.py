"""Structured outputs: lenient parsing, validation, retries, constrained decoding, function calling, scoring."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers.llm import ChatResult
from app.structured import engine, presets
from app.structured.constrained import Decoder, Unsupported, digit_template
from app.structured.jsonfix import check_schema, check_text, extract_json, validate

client = TestClient(app)
TICKET = presets.SCHEMAS["support_ticket"]["schema"]


def _reply(text):
    return ChatResult(text=text, model="fake:m", provider="fake", input_tokens=10, output_tokens=5, cost_usd=0.001,
                      latency_ms=1.0)


def test_extract_json_repairs():
    assert extract_json('Sure! ```json\n{"a": 1,}\n``` hope it helps') == (
        {"a": 1}, ["removed Markdown code fence", "removed trailing comma"])
    assert extract_json("{'a': True, 'b': None}")[0] == {"a": True, "b": None}
    assert extract_json('{"s": "brace } and \\" quote"}')[0] == {"s": 'brace } and " quote'}
    with pytest.raises(ValueError, match="cut off"):
        extract_json('{"a": [1, 2')
    with pytest.raises(ValueError, match="No JSON"):
        extract_json("I can't help with that")


def test_validation_errors_have_paths():
    errs = validate({"category": "sales", "priority": "low", "sentiment": "neutral", "summary": "x", "needs_human": "no",
                     "extra": 1}, TICKET)
    paths = {e["path"] for e in errs}
    assert {"$.category", "$.needs_human", "$"} <= paths
    inv = presets.SCHEMAS["invoice"]["schema"]
    bad = {"invoice_number": "1", "vendor": "v", "date": "15/10/2026", "currency": "USD", "total": 1,
           "line_items": [{"description": "d", "quantity": 0, "unit_price": 1}]}
    paths = {e["path"] for e in validate(bad, inv)}
    assert paths == {"$.date", "$.line_items[0].quantity"}


def test_schema_checks():
    with pytest.raises(ValueError, match="Invalid JSON Schema"):
        check_schema({"type": "nope"})
    with pytest.raises(ValueError, match="nested quantifiers"):
        check_schema({"type": "string", "pattern": "^(a+)+$"})
    check_schema(presets.SCHEMAS["meeting"]["schema"])


def test_retry_feeds_errors_back(monkeypatch):
    good = ('{"category": "billing", "priority": "urgent", "sentiment": "negative", "summary": "Double charge", '
            '"needs_human": true}')
    replies = iter(['{"category": "sales"}', good])
    seen = []

    def fake_chat(msgs, *a, **k):
        seen.append(msgs)
        return _reply(next(replies))

    monkeypatch.setattr(engine, "chat", fake_chat)
    r = engine.run_schema(TICKET, "charged twice", "fake:m", "retry", 2)
    assert r["valid"] and r["retries"] == 1 and r["usage"]["cost_usd"] == 0.002
    assert "$.category" in seen[1][-1]["content"] and seen[1][-2]["role"] == "assistant"
    once = iter(['{"category": "sales"}'])
    monkeypatch.setattr(engine, "chat", lambda *a, **k: _reply(next(once)))
    r = engine.run_schema(TICKET, "charged twice", "fake:m", "prompt")
    assert not r["valid"] and r["parsed"] and r["retries"] == 0


class FakeScorer:
    """Picks the last option and returns fixed text: a deliberately bad model, to show validity by construction."""

    def __init__(self):
        self.prefixes = []

    def choose(self, prefix, options):
        self.prefixes.append(prefix)
        return len(options) - 1 if "]" not in options else min(1, len(options) - 1) if prefix.count(",") < 6 else 0

    def gen(self, prefix, kind, limit):
        if kind.startswith("template:"):
            return kind.split(":", 1)[1].replace("#", "7")
        return {"string": 'he said "hi"\n', "integer": "99999", "number": "-3.5"}[kind]


@pytest.mark.parametrize("name", list(presets.SCHEMAS))
def test_constrained_output_always_valid(name):
    schema = presets.SCHEMAS[name]["schema"]
    dec = Decoder(FakeScorer())
    value = dec.value(schema)
    rep = check_text(dec.out, schema)
    assert rep["valid"], rep["errors"]
    assert rep["value"] == value and json.loads(dec.out) == value


def test_constrained_details():
    assert digit_template({"format": "date"}) == "####-##-##"
    assert digit_template({"pattern": "^\\d{2}:\\d{2}$"}) == "##:##"
    assert digit_template({"pattern": "^[a-z]+$"}) is None
    dec = Decoder(FakeScorer())
    assert dec.value({"type": "integer", "minimum": 1, "maximum": 5}) == 5 and "clamped" in dec.notes[0]
    with pytest.raises(Unsupported, match=r"\$ref"):
        Decoder(FakeScorer()).value({"$ref": "#/$defs/x"})


def test_strict_schema_makes_optional_nullable():
    s = engine.strict_schema({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                              "required": ["a"]})
    assert s["required"] == ["a", "b"] and s["properties"]["b"]["type"] == ["integer", "null"]
    assert s["additionalProperties"] is False


def test_field_accuracy():
    gold = presets.eval_cases()["extraction"][4]["gold"]
    pred = {"date": "2026-11-03", "start_time": "14:30", "duration_minutes": 90, "attendees": ["Dana", "priya", "Marco"],
            "location": "the Harbor conference room"}
    assert engine.field_accuracy(pred, gold)["score"] == 1.0
    pred["duration_minutes"] = 60
    pred["attendees"] = ["Priya"]
    acc = engine.field_accuracy(pred, gold)
    assert acc["score"] == 0.6 and not acc["fields"]["attendees"]
    assert engine.field_accuracy("not an object", gold)["score"] == 0.0


def test_tools_run_and_validate():
    assert presets.run_tool("get_weather", {"city": "Tokyo", "unit": "fahrenheit"})["temperature"] == 64.4
    assert presets.run_tool("convert_currency", {"amount": 100, "from_currency": "GBP", "to_currency": "JPY"})["result"] == 19139.24
    assert presets.run_tool("days_between", {"start": "2026-03-01", "end": "2026-07-04"})["days"] == 125
    assert presets.run_tool("calculator", {"expression": "0.175 * 2,340"})["result"] == 409.5


def test_prompt_function_calling_loop(monkeypatch):
    replies = iter(['{"tool": "get_weather", "arguments": {"city": "Tokyo", "unit": "kelvin"}}',
                    '{"tool": "get_weather", "arguments": {"city": "Tokyo", "unit": "fahrenheit"}}',
                    '{"tool": "final_answer", "arguments": {"answer": "It is 64.4 F and cloudy in Tokyo."}}'])
    monkeypatch.setattr(engine, "chat", lambda *a, **k: _reply(next(replies)))
    case = presets.eval_cases()["tools"][0]
    r = engine.run_tools(case["prompt"], "fake:m", "prompt")
    calls = [t for t in r["trace"] if t["type"] == "call"]
    assert [c["valid"] for c in calls] == [False, True] and "kelvin" in calls[0]["errors"][0]["message"]
    assert engine.score_tools(r, case) == {"tool_ok": True, "args_ok": True, "valid_calls": 1, "calls": 2, "answer_ok": True}


def test_api():
    p = client.get("/api/structured/presets").json()
    assert set(p["schemas"]) == {"support_ticket", "invoice", "meeting", "review"} and len(p["eval"]["tools"]) == 8
    r = client.post("/api/structured/validate", json={"schema": TICKET, "text": '{"category": "billing",}'}).json()
    assert r["parsed"] and not r["valid"] and r["repairs"] == ["removed trailing comma"]
    assert client.post("/api/structured/validate", json={"schema": {"type": 5}, "text": "{}"}).status_code == 400
    r = client.post("/api/structured/run", json={"case_id": "ticket-1", "model": "echo:extractive", "strategy": "prompt"}).json()
    assert not r["valid"] and r["accuracy"]["score"] == 0.0
    for strategy in ("constrained", "native"):
        bad = client.post("/api/structured/run", json={"case_id": "ticket-1", "model": "echo:extractive", "strategy": strategy})
        assert bad.status_code == 400
    assert client.post("/api/structured/run", json={"case_id": "nope"}).status_code == 404
    assert client.post("/api/structured/run", json={"model": "bogus:x", "case_id": "ticket-1"}).status_code == 400
    r = client.post("/api/structured/tools", json={"case_id": "days", "model": "echo:extractive"}).json()
    assert r["score"]["calls"] == 0 and r["trace"][-1]["type"] == "final"


def test_loop_stop_and_final_unwrap():
    from app.structured.constrained import _loop_start
    assert _loop_start([5, 1, 2, 1, 2]) == 3 and _loop_start([7, 7, 7]) == 2
    assert _loop_start([7, 7]) is None and _loop_start([1, 2, 3]) is None
    assert engine._unwrap_final('{"tool": "final_answer", "arguments": {"answer": "It is \\"warm\\"') == 'It is "warm"'
    assert engine._unwrap_final("plain answer") == "plain answer"


def test_review_fixes():
    from app.structured.constrained import fit_bounds
    # repairs never touch string contents; whole-reply JSON (scalars, fenced snippets inside values) parses as is
    assert extract_json('{"a": "x, }", "b": "None", "c": None,}')[0] == {"a": "x, }", "b": "None", "c": None}
    assert extract_json('"hello"') == ("hello", []) and extract_json("42") == (42, [])
    assert extract_json(json.dumps({"code": "```py\nprint(1)\n```"}))[0] == {"code": "```py\nprint(1)\n```"}
    # no remote $ref fetching; slow regexes time out instead of hanging
    assert "only references inside" in validate({}, {"$ref": "https://example.com/s.json"})[0]["message"]
    assert "took too long" in validate("a" * 40 + "b", {"type": "string", "pattern": "^(a|a)*$"})[0]["message"]
    # bounds
    assert fit_bounds(0, {"exclusiveMinimum": 0}, True) == 1 and fit_bounds(0, {"minimum": 0.5}, True) == 1
    assert fit_bounds(0.0, {"exclusiveMinimum": 0, "maximum": 1}, False) == 0.5
    with pytest.raises(Unsupported, match="array items"):
        Decoder(FakeScorer()).value({"type": "array", "minItems": 9, "items": {"type": "string"}})
    # strict-mode nulls for omitted optional keys are dropped
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}
    value = {"a": "x", "b": None}
    assert engine.drop_strict_nulls(value, schema) == ["$.b"] and value == {"a": "x"}


def test_review_fixes_round2():
    with pytest.raises(ValueError, match="patternProperties"):
        check_schema({"type": "object", "patternProperties": {"^a": {"type": "string"}}})
    for text in ("NaN", '{"a": Infinity}'):
        with pytest.raises(ValueError):
            extract_json(text)
    slow = {"not": {"type": "string", "pattern": "^(a|a)*$"}}
    assert "took too long" in validate("a" * 40 + "b", slow)[0]["message"]
    schema = {"type": "object", "properties": {"n": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}
    value = {"n": None}
    assert engine.drop_strict_nulls(value, schema) == [] and value == {"n": None}
