import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
BACKEND = Path(__file__).resolve().parents[1]


def rpc(method, params=None, id_=1, **kw):
    return client.post("/api/mcp", json={"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}, **kw)


def test_mcp_handshake_list_and_call():
    r = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}})
    assert r.status_code == 200 and r.json()["result"]["capabilities"]["tools"] is not None
    assert r.headers["mcp-protocol-version"] == "2025-06-18"
    assert client.post("/api/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}).status_code == 202
    tools = {t["name"]: t for t in rpc("tools/list").json()["result"]["tools"]}
    assert {"search_knowledge_base", "calculator", "find_outlier"} <= set(tools)
    assert tools["calculator"]["inputSchema"]["required"] == ["expression"]
    res = rpc("tools/call", {"name": "calculator", "arguments": {"expression": "2400 * 0.15 + 99"}}).json()["result"]
    assert not res["isError"] and res["structuredContent"]["result"] == 459.0


def test_mcp_errors():
    assert rpc("nope").json()["error"]["code"] == -32601
    assert rpc("tools/call", {"name": "rm_rf"}).json()["error"]["code"] == -32602
    bad = rpc("tools/call", {"name": "calculator", "arguments": {"expression": "2**999999"}}).json()["result"]
    assert bad["isError"]
    extra = rpc("tools/call", {"name": "calculator", "arguments": {"expression": "1", "x": 1}}).json()["result"]
    assert extra["isError"] and "unknown argument" in extra["content"][0]["text"]
    assert client.post("/api/mcp", content=b"{oops", headers={"content-type": "application/json"}).json()["error"]["code"] == -32700
    assert client.post("/api/mcp", json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}]).status_code == 400
    assert rpc("ping", headers={"Origin": "https://evil.example"}).status_code == 403
    assert rpc("ping", headers={"Origin": "http://localhost:5173"}).status_code == 200
    assert rpc("ping", headers={"Origin": "http://localhost:8080"}).status_code == 200  # Docker nginx
    # DNS rebinding: attacker's page origin matches the Host header the browser sends
    assert rpc("ping", headers={"Origin": "http://evil.example:8000", "Host": "evil.example:8000"}).status_code == 403


def test_mcp_stdio_transport():
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "calculator", "arguments": {"expression": "6*7"}}}]
    out = subprocess.run([sys.executable, "-m", "app.multiagent.stdio"], cwd=BACKEND, capture_output=True, text=True,
                         input="\n".join(json.dumps(m) for m in msgs) + "\n", timeout=120)
    lines = [json.loads(x) for x in out.stdout.splitlines()]
    assert [x["id"] for x in lines] == [1, 2]
    assert lines[0]["result"]["protocolVersion"] == "2024-11-05"
    assert lines[1]["result"]["structuredContent"]["result"] == 42


def _run(question, **kw):
    events, final = [], None
    with client.stream("POST", "/api/agents/run", json={"question": question, **kw}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    for part in body.strip().split("\n\n"):
        ev = part.split("\n")[0].removeprefix("event: ")
        data = json.loads(part.split("\n")[1].removeprefix("data: "))
        if ev == "step":
            events.append(data)
        elif ev == "done":
            final = data
        else:
            raise AssertionError(data)
    return events, final


def test_multi_agent_graph_runs_end_to_end():
    client.post("/api/rag/load-samples")
    events, final = _run("What is Isolation Forest used for?")
    assert [e["node"] for e in events][:4] == ["planner", "researcher", "writer", "critic"]
    research = events[1]["event"]
    assert research["mcp"][0]["request"]["method"] == "initialize"
    assert research["observations"][0]["tool"] == "search_knowledge_base"
    assert final["critique"]["approved"] and final["critique"]["grounding"] >= 0.5
    assert "isolation" in final["answer"].lower()


def test_planner_combines_tools_and_calculates():
    events, final = _run("calculate 2400 * 0.15 + 99")
    assert events[0]["event"]["plan"][0] == {"tool": "calculator", "arguments": {"expression": "2400 * 0.15 + 99"}}
    assert "459" in final["answer"]
    from app.multiagent.graph import heuristic_plan
    assert heuristic_plan("calculate 100 * 5 × 2")[0]["arguments"]["expression"] == "100 * 5 * 2"


def test_agents_validation_and_graph():
    assert client.post("/api/agents/run", json={"question": "hi", "model": "nope:x"}).status_code == 400
    assert client.post("/api/agents/run", json={"question": "hi", "max_revisions": 9}).status_code == 422
    g = client.get("/api/agents/graph").json()
    assert "critic" in g["mermaid"] and g["nodes"][0] == "planner"


def test_critic_rejects_ungrounded_draft_and_revision_loop_is_bounded():
    from app.multiagent import graph
    obs = [{"tool": "calculator", "arguments": {}, "is_error": False, "result": {"expression": "1+1", "result": 2}}]
    state = {"question": "q", "model": "echo:extractive", "observations": obs, "draft": "Paris is the capital of France",
             "events": [], "usage": [], "revisions": 0, "max_revisions": 1}
    out = graph.critic(state)
    assert not out["critique"]["approved"] and not out["critique"]["final"]
    assert graph._after_critic({**state, **out}) == "writer"
    out2 = graph.critic({**state, "revisions": 1})
    assert out2["critique"]["final"] and graph._after_critic({**state, **out2}) == graph.END


def test_grounding_counts_numbers():
    from app.multiagent.graph import grounding
    obs = [{"result": {"expression": "6*7", "result": 42}}]
    assert grounding("6*7 = 42", obs) == 1.0
    assert grounding("The answer is 99", obs) < 0.5
    assert grounding("6*7 is 42 [1].", obs) == 1.0


def test_grounding_accepts_percentages_of_fractions():
    from app.multiagent.graph import grounding
    obs = [{"result": {"scores": [{"label": "positive", "score": 0.8734}]}}]
    assert grounding("positive (87%)", obs) == 1.0
    assert grounding("positive (87 %)", obs) == 1.0
    assert grounding("positive 87 percent", obs) == 1.0
    assert grounding("uptime 87\u00a0%", [{"result": {"text": "uptime 87\u00a0%"}}]) == 1.0
    assert grounding("10 % 3 = 1", [{"result": {"expression": "10 % 3", "value": 1}}]) == 1.0
    assert grounding("positive 87", obs) < 1.0
    assert grounding("87%", [{"result": {"value": -0.87}}]) == 0.0
    assert grounding("87%", [{"result": {"value": "\u22120.87"}}]) == 0.0
    assert grounding("87%", [{"result": {"text": "-87 percent"}}]) == 0.0
    assert grounding("-87%", [{"result": {"value": -0.87}}]) == 1.0
    assert grounding("-1000%", [{"result": {"value": -1.0}}]) == 0.0
    assert grounding("87%", [{"result": {"expression": "1-0.87", "value": 0.13}}]) == 0.0
    assert grounding("-87%", [{"result": {"text": "-0.87%"}}]) == 0.0
    assert grounding("15%", [{"result": {"text": "5-15%"}}]) == 1.0
    assert grounding("3.5%", [{"result": {"value": 3.5}}]) == 0.0
    assert grounding("3.5%", [{"result": {"value": 0.035}}]) == 1.0
    assert grounding("3.5%", [{"result": {"text": "3.5 %"}}]) == 1.0
    assert grounding("3.5%", [{"result": {"text": "0.035 percent"}}]) == 0.0
    assert grounding("3.5%", [{"result": {"text": "0.035 %"}}]) == 0.0
