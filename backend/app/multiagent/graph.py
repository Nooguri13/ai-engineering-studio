"""Planner -> Researcher -> Writer -> Critic, as a LangGraph state machine with a bounded revision loop.

- Planner: turns the question into tool calls (LLM JSON plan; falls back to the semantic router).
- Researcher: executes the plan through the MCP client, so every call is a JSON-RPC tools/call.
- Writer: drafts an answer grounded only in the observations (and the critic's feedback on revisions).
- Critic: approves or sends the draft back; a deterministic grounding check backs up small or no-LLM models.
"""
import json
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.router import route
from app.multiagent.mcp import InProcessClient
from app.multiagent.tools import TOOLS
from app.providers.llm import chat

ROUTER_TOOL = {"knowledge_base": "search_knowledge_base", "recommend": "recommend_courses", "calculator": "calculator",
               "sentiment": "classify_sentiment", "outlier_check": "find_outlier"}


class State(TypedDict, total=False):
    question: str
    model: str | None
    max_revisions: int
    plan: list[dict]
    observations: list[dict]
    draft: str
    critique: dict
    revisions: int
    events: list[dict]
    usage: list[dict]


def _event(agent: str, summary: str, t0: float, **extra) -> dict:
    return {"agent": agent, "summary": summary, "ms": round((time.perf_counter() - t0) * 1000), **extra}


def _llm(state: State, system: str, user: str, max_tokens: int, agent: str) -> tuple[str, dict]:
    res = chat([{"role": "system", "content": system}, {"role": "user", "content": user}], state.get("model"),
               temperature=0.1, max_tokens=max_tokens, feature=f"multiagent:{agent}")
    return res.text, {"agent": agent, **res.dict()}


def _json(text: str) -> Any:
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


def _is_builtin(state: State) -> bool:
    return (state.get("model") or "").startswith("echo:")


def heuristic_plan(question: str) -> list[dict]:
    """Router fallback: the top tool, plus a knowledge-base lookup when the question also asks for an explanation."""
    tool = ROUTER_TOOL[route(question)[0]["tool"]]
    if tool == "calculator":
        expr = max(re.findall(r"[\d.()\s+\-*/^%x×]+", question), key=lambda m: sum(c.isdigit() for c in m), default="")
        expr = re.sub("[x×]", "*", expr).strip()
        plan = [{"tool": "calculator", "arguments": {"expression": expr}}] if expr else []
        rest = re.sub(re.escape(expr), " ", question) if expr else question
        if len(re.findall(r"[a-zA-Z]{4,}", rest)) >= 4 or not plan:
            plan.append({"tool": "search_knowledge_base", "arguments": {"query": question[:500], "k": 3}})
        return plan
    if tool == "find_outlier":
        items = [p.strip() for p in question.split(":", 1)[-1].replace("\n", ",").split(",") if p.strip()]
        if 3 <= len(items) <= 30:
            return [{"tool": "find_outlier", "arguments": {"items": [i[:200] for i in items]}}]
        tool = "search_knowledge_base"
    if tool == "classify_sentiment":
        text = question.split(":", 1)[-1].strip() or question
        return [{"tool": "classify_sentiment", "arguments": {"text": text[:2000]}}]
    if tool == "recommend_courses":
        return [{"tool": "recommend_courses", "arguments": {"query": question[:300], "k": 3}},
                {"tool": "search_knowledge_base", "arguments": {"query": question[:500], "k": 2}}]
    return [{"tool": "search_knowledge_base", "arguments": {"query": question[:500], "k": 3}}]


def planner(state: State) -> State:
    t0 = time.perf_counter()
    catalog = "\n".join(f"- {t.name}: {t.description} args={json.dumps(t.schema['properties'])}" for t in TOOLS.values())
    plan, source, usage = None, "router", []
    fallback = heuristic_plan(state["question"])
    if not _is_builtin(state):
        text, u = _llm(state, "You are the planner in a multi-agent system. Choose 1-3 tool calls that gather what "
                       "is needed to answer. Reply with ONLY a JSON list like "
                       '[{"tool": "search_knowledge_base", "arguments": {"query": "..."}}].\nTools:\n' + catalog,
                       state["question"], 200, "planner")
        usage.append(u)
        parsed = _json(text)
        if isinstance(parsed, list):
            plan = [s for s in parsed if isinstance(s, dict) and s.get("tool") in TOOLS
                    and isinstance(s.get("arguments", {}), dict)][:3] or None
            source = "llm" if plan else "router (LLM plan was invalid)"
        if plan and fallback[0]["tool"] not in {s["tool"] for s in plan}:
            # Guardrail for small models: the plan must include the tool the embedding router is most sure about.
            plan, source = None, f"router (LLM plan skipped {fallback[0]['tool']})"
    plan = plan or fallback
    steps = "; ".join(f"{s['tool']}({json.dumps(s.get('arguments', {}))[:80]})" for s in plan)
    return {"plan": plan, "usage": state.get("usage", []) + usage,
            "events": state.get("events", []) + [_event("planner", f"Plan via {source}: {steps}", t0, plan=plan)]}


def researcher(state: State) -> State:
    t0 = time.perf_counter()
    client = InProcessClient()
    client.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "studio-researcher", "version": "1.0"}})
    observations = []
    for step in state["plan"]:
        res = client.request("tools/call", {"name": step["tool"], "arguments": step.get("arguments", {})})
        observations.append({"tool": step["tool"], "arguments": step.get("arguments", {}), "is_error": res["isError"],
                             "result": res.get("structuredContent") or res["content"][0]["text"]})
    ok = sum(not o["is_error"] for o in observations)
    return {"observations": observations,
            "events": state["events"] + [_event("researcher", f"{ok}/{len(observations)} MCP tool calls succeeded",
                                                t0, observations=observations, mcp=client.transcript)]}


def _evidence(obs: list[dict]) -> str:
    return "\n\n".join(f"[{i + 1}] {o['tool']} -> {json.dumps(o['result'], default=str)[:12000]}" for i, o in enumerate(obs))


def extractive_answer(obs: list[dict]) -> str:
    parts = []
    for o in obs:
        r = o["result"]
        if o["is_error"] or not isinstance(r, dict):
            parts.append(f"{o['tool']} failed: {r}")
        elif o["tool"] == "calculator":
            parts.append(f"{r['expression']} = {r['result']}")
        elif o["tool"] == "classify_sentiment":
            parts.append(f"Sentiment: {r['scores'][0]['label']} ({r['scores'][0]['score']:.0%})")
        elif o["tool"] == "find_outlier":
            parts.append(f"The outlier is {r['outlier']}.")
        elif o["tool"] == "recommend_courses":
            parts.append("Recommended: " + "; ".join(f"{i['title']} ({i['level']})" for i in r["items"]))
        elif r.get("results"):
            top = r["results"][0]
            parts.append(f"{top['text'][:400].strip()} [{top['source']}]")
    return "\n\n".join(parts) or "No evidence was found."


def writer(state: State) -> State:
    t0 = time.perf_counter()
    obs, crit, usage = state["observations"], state.get("critique"), []
    if _is_builtin(state):
        draft = extractive_answer(obs)
    else:
        feedback = f"\n\nA critic rejected your previous draft:\n{state.get('draft', '')}\nFeedback: {crit['feedback']}" \
            if crit and not crit.get("approved") else ""
        draft, u = _llm(state, "You are the writer. Answer the question using ONLY the evidence. Cite evidence as [n]. "
                        "Be concise (under 150 words). If the evidence is insufficient, say so.",
                        f"Question: {state['question']}\n\nEvidence:\n{_evidence(obs)}{feedback}", 350, "writer")
        usage.append(u)
    n = state.get("revisions", 0) + (1 if crit else 0)
    label = "Revised draft" if crit else "Draft"
    return {"draft": draft, "revisions": n, "usage": state.get("usage", []) + usage,
            "events": state["events"] + [_event("writer", f"{label} ({len(draft.split())} words)", t0, draft=draft)]}


_STOP = set("the a an of and or to in is are was for on with that this it as by be from at what how why which".split())


def grounding(draft: str, obs: list[dict]) -> float:
    """Share of the draft's content words that appear in the evidence: a cheap hallucination signal."""
    def stems(text: str) -> list[str]:  # crude stemming: "anomalies"/"anomaly" and "outliers"/"outlier" match
        words = [w.strip(".") for w in re.findall(r"[a-z0-9.]+", text.lower())]
        return [w[:6] if w.isalpha() else w for w in words if w not in _STOP and (len(w) > 2 or w.isdigit())]
    # a minus is a sign only when it doesn't follow a value ("1-0.87" is subtraction, "5-15%" a range)
    sign = r"(?:(?<![\w.)%])([-\u2212]))?"

    def pct(text: str) -> str:  # "87%" / "87 percent" -> "87pct", "-87%" -> "neg87pct", in draft and evidence
        return re.sub(sign + r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:%|percent\b)",
                      lambda m: f"{'neg' if m[1] else ''}{m[2]}pct", text, flags=re.I)
    draft = re.sub(r"\[\d+\]", " ", draft)  # citation markers aren't claims
    words = stems(pct(draft))
    raw = json.dumps([o["result"] for o in obs], default=str, ensure_ascii=False)
    raw = pct(raw)
    ev = set(stems(raw))
    # a fraction like 0.87 supports "87%" (and -0.87 supports "-87%"), but not a bare "87"
    ev |= {f"{'neg' if neg else ''}{p:g}pct"
           for neg, f in re.findall(r"(?:(?<![\w.)%])([-\u2212])|(?<![\w.\-\u2212]))(0\.\d+|1\.0+)(?!\d|pct)", raw)
           for p in (round(float(f) * 100), round(float(f) * 100, 1))}
    return sum(w in ev for w in words) / len(words) if words else 0.0


def critic(state: State) -> State:
    t0 = time.perf_counter()
    draft, obs, usage = state["draft"], state["observations"], []
    g = grounding(draft, obs)
    approved, feedback, source = g >= 0.5, "", "grounding check"
    if not approved:
        feedback = f"Only {g:.0%} of the content words are supported by the evidence; stick to the evidence."
    if approved and not _is_builtin(state):
        text, u = _llm(state, "You are a strict critic. Check the answer against the evidence: is it correct, "
                       'complete and supported? Reply with ONLY JSON {"approved": true|false, "feedback": "..."}.',
                       f"Question: {state['question']}\n\nEvidence:\n{_evidence(obs)}\n\nAnswer:\n{draft}", 150, "critic")
        usage.append(u)
        verdict = _json(text)
        if isinstance(verdict, dict) and isinstance(verdict.get("approved"), bool):
            approved, feedback, source = verdict["approved"], str(verdict.get("feedback", ""))[:300], "LLM critic"
    final = approved or state.get("revisions", 0) >= state.get("max_revisions", 1)
    summary = ("Approved" if approved else "Rejected" + ("; revision budget exhausted" if final else "; sent back"))
    return {"critique": {"approved": approved, "feedback": feedback, "grounding": round(g, 3), "source": source,
                         "final": final},
            "usage": state.get("usage", []) + usage,
            "events": state["events"] + [_event("critic", f"{summary} ({source}, grounding {g:.0%})", t0,
                                                feedback=feedback, grounding=round(g, 3))]}


def _after_critic(state: State) -> str:
    return END if state["critique"]["final"] else "writer"


def build():
    g = StateGraph(State)
    for name, fn in (("planner", planner), ("researcher", researcher), ("writer", writer), ("critic", critic)):
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", _after_critic, {"writer": "writer", END: END})
    return g.compile()


GRAPH = build()
