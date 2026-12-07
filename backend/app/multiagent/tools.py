"""Studio capabilities as typed tools (name + JSON Schema + handler). The MCP server exposes exactly these, and
the multi-agent researcher calls them through MCP, so external clients and internal agents share one contract."""
from dataclasses import dataclass
from typing import Any, Callable

from app.agent.router import _safe_eval
from app.ml import anomaly, classifier, recommender
from app.rag.pipeline import retrieve


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[..., Any]


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _search(query: str, k: int = 3) -> dict:
    hits = retrieve(query, k=k)
    return {"results": [{"source": h["metadata"].get("source"), "score": round(h["score"], 3), "text": h["text"][:600]}
                        for h in hits]}


def _calc(expression: str) -> dict:
    expr = expression.replace("^", "**").replace("×", "*")
    return {"expression": expression, "result": _safe_eval(expr)}


def _recommend(query: str, k: int = 3) -> dict:
    return {"items": [{"title": i["title"], "level": i["level"], "type": i["type"]} for i in recommender.search(query, k)]}


def _sentiment(text: str) -> dict:
    return {"scores": classifier.zero_shot(text, ["positive", "negative", "neutral"])}


def _outlier(items: list[str]) -> dict:
    res = anomaly.detect_text(items, threshold=1.0)
    return {"outlier": max(res, key=lambda r: r["z"])["text"], "scores": res}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_knowledge_base", "Semantic search over the Studio knowledge base. Use for facts, definitions and "
         "explanations of AI concepts.",
         _obj({"query": {"type": "string", "minLength": 1, "maxLength": 500},
               "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 3}}, ["query"]), _search),
    Tool("calculator", "Evaluate an arithmetic expression (+ - * / ^ % and parentheses).",
         _obj({"expression": {"type": "string", "minLength": 1, "maxLength": 200}}, ["expression"]), _calc),
    Tool("recommend_courses", "Recommend learning resources from the course catalog for a topic.",
         _obj({"query": {"type": "string", "minLength": 1, "maxLength": 300},
               "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 3}}, ["query"]), _recommend),
    Tool("classify_sentiment", "Zero-shot sentiment of a text: positive, negative or neutral.",
         _obj({"text": {"type": "string", "minLength": 1, "maxLength": 2000}}, ["text"]), _sentiment),
    Tool("find_outlier", "Find the semantically odd item out of a list of 3-30 short texts.",
         _obj({"items": {"type": "array", "items": {"type": "string", "maxLength": 200}, "minItems": 3,
                         "maxItems": 30}}, ["items"]), _outlier),
]}


def validate(tool: Tool, args: Any) -> dict:
    """Small JSON-Schema subset validator (types, required, bounds) so bad arguments fail before running a tool."""
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    props, out = tool.schema["properties"], {}
    unknown = set(args) - set(props)
    if unknown:
        raise ValueError(f"unknown argument(s): {', '.join(sorted(unknown))}")
    for name, spec in props.items():
        if name not in args:
            if name in tool.schema["required"]:
                raise ValueError(f"missing required argument '{name}'")
            if "default" in spec:
                out[name] = spec["default"]
            continue
        v = args[name]
        t = spec["type"]
        if t == "string":
            if not isinstance(v, str) or not spec.get("minLength", 0) <= len(v.strip() and v) <= spec.get("maxLength", 10**6):
                raise ValueError(f"'{name}' must be a string of {spec.get('minLength', 0)}-{spec.get('maxLength')} chars")
        elif t == "integer":
            if isinstance(v, bool) or not isinstance(v, int) or not spec["minimum"] <= v <= spec["maximum"]:
                raise ValueError(f"'{name}' must be an integer in [{spec['minimum']}, {spec['maximum']}]")
        elif t == "array":
            if (not isinstance(v, list) or not spec["minItems"] <= len(v) <= spec["maxItems"]
                    or not all(isinstance(x, str) and 0 < len(x.strip()) and len(x) <= spec["items"]["maxLength"] for x in v)):
                raise ValueError(f"'{name}' must be a list of {spec['minItems']}-{spec['maxItems']} non-empty strings")
        out[name] = v
    return out
