"""Agentic orchestration: a semantic router picks the right tool, then the LLM composes the answer.

This mirrors how production agents work (tool selection -> execution -> synthesis) while still
running on small local models that can't do reliable function calling.
"""
import ast
import math
import re
import operator

import numpy as np

from app.ml import anomaly, classifier, recommender
from app.providers.embeddings import embed_texts
from app.providers.llm import chat
from app.rag.pipeline import build_messages, retrieve

TOOLS = {
    "knowledge_base": "answer questions using uploaded documents, explain concepts, what is, how does, tell me about",
    "recommend": "recommend courses, suggest what to learn next, find resources, tutorials, similar content",
    "calculator": "calculate math arithmetic numbers sum multiply divide percent compute",
    "sentiment": "analyze sentiment, classify the tone or emotion of this text, is this review positive or negative",
    "outlier_check": "find the odd one out, which of these items is an outlier or anomaly",
}

_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


def _safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _ops:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(right) > 100 or (abs(left) > 1 and abs(right) * math.log10(abs(left)) > 30)):
                raise ValueError("exponent too large")
            result = _ops[type(n.op)](left, right)
            if isinstance(result, int) and abs(result) > 10**30:
                raise ValueError("result too large")
            return result
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ops:
            return _ops[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval").body)


def route(query: str) -> list[dict]:
    names = list(TOOLS)
    vecs = embed_texts([query] + list(TOOLS.values()))
    sims = vecs[1:] @ vecs[0]
    if any(c.isdigit() for c in query) and any(op in query for op in "+-*/^%"):
        sims[names.index("calculator")] += 0.3
    order = np.argsort(-sims)
    return [{"tool": names[i], "score": round(float(sims[i]), 4)} for i in order]


def run(query: str, model: str | None = None) -> dict:
    ranking = route(query)
    tool = ranking[0]["tool"]
    steps = [{"step": "route", "detail": f"Semantic router selected '{tool}'", "ranking": ranking}]

    if tool == "calculator":
        matches = re.findall(r"[\d.()\s+\-*/x^%]+", query)
        expr = max(matches, key=lambda m: sum(ch.isdigit() for ch in m), default="")
        expr = expr.replace("^", "**").replace("x", "*")
        try:
            result = _safe_eval(expr.strip())
            steps.append({"step": "tool", "detail": f"calculator({expr.strip()}) = {result}"})
            return {"tool": tool, "answer": f"{expr.strip()} = {result}", "steps": steps}
        except Exception as e:  # noqa: BLE001
            steps.append({"step": "tool", "detail": f"calculator failed: {e}; falling back to knowledge base"})
            tool = "knowledge_base"

    if tool == "recommend":
        items = recommender.search(query, 5)
        steps.append({"step": "tool", "detail": f"recommender.search returned {len(items)} items"})
        listing = "\n".join(f"- {i['title']} ({i['level']}, {i['type']})" for i in items)
        res = chat([{"role": "system", "content": "You are a learning advisor. Briefly explain why each fits."},
                    {"role": "user", "content": f"User asked: {query}\nCandidates:\n{listing}"}], model,
                   max_tokens=300, feature="agent")
        return {"tool": tool, "answer": res.text, "items": items, "steps": steps, "usage": res.dict()}

    if tool == "sentiment":
        scores = classifier.zero_shot(query, ["positive", "negative", "neutral"])
        steps.append({"step": "tool", "detail": f"zero-shot classifier: {scores[0]['label']}"})
        return {"tool": tool, "answer": f"Sentiment: **{scores[0]['label']}** ({scores[0]['score']:.0%})",
                "scores": scores, "steps": steps}

    if tool == "outlier_check":
        parts = [p.strip() for p in query.split(":", 1)[-1].replace("\n", ",").split(",") if p.strip()]
        if len(parts) >= 3:
            res = anomaly.detect_text(parts, threshold=1.0)
            odd = max(res, key=lambda r: r["z"])
            steps.append({"step": "tool", "detail": f"embedding outlier detection over {len(parts)} items"})
            return {"tool": tool, "answer": f"The outlier is **{odd['text']}** (z={odd['z']})", "results": res,
                    "steps": steps}
        tool = "knowledge_base"

    hits = retrieve(query)
    steps.append({"step": "tool", "detail": f"vector search retrieved {len(hits)} chunks"})
    res = chat(build_messages(query, hits), model, feature="agent")
    return {"tool": "knowledge_base", "answer": res.text, "sources": hits, "steps": steps, "usage": res.dict()}
