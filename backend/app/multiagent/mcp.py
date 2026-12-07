"""Minimal Model Context Protocol server (JSON-RPC 2.0). Transport-agnostic: `handle()` takes one parsed message
and returns the response (or None for notifications). Served over Streamable HTTP at POST /mcp and over stdio by
`python -m app.multiagent.stdio`, so Claude Desktop, Cursor or the MCP Inspector can use the Studio's tools."""
import json
from typing import Any

from app.multiagent.tools import TOOLS, validate

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "ai-engineering-studio", "version": "1.0.0"}
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


def _err(id_: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def call_tool(name: str, arguments: Any) -> dict:
    """tools/call result. Tool failures are reported in-band (isError) so the model can see and recover from them."""
    tool = TOOLS[name]
    try:
        result = tool.fn(**validate(tool, arguments))
        return {"content": [{"type": "text", "text": json.dumps(result, default=str)}],
                "structuredContent": result, "isError": False}
    except Exception as e:  # noqa: BLE001
        return {"content": [{"type": "text", "text": f"{name} failed: {e}"}], "isError": True}


def handle(msg: Any) -> dict | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _err(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "Invalid JSON-RPC request")
    method, params, id_ = msg["method"], msg.get("params") or {}, msg.get("id")
    if "id" not in msg:
        return None  # notification (e.g. notifications/initialized): no response
    if not isinstance(params, dict):
        return _err(id_, INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                  "capabilities": {"tools": {"listChanged": False}}, "serverInfo": SERVER_INFO,
                  "instructions": "Tools over the AI Engineering Studio: knowledge-base search, calculator, "
                                  "course recommendations, sentiment and outlier detection."}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.schema}
                            for t in TOOLS.values()]}
    elif method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            return _err(id_, INVALID_PARAMS, f"Unknown tool: {name}")
        result = call_tool(name, params.get("arguments", {}))
    else:
        return _err(id_, METHOD_NOT_FOUND, f"Method not found: {method}")
    return {"jsonrpc": "2.0", "id": id_, "result": result}


class InProcessClient:
    """MCP client over a direct function transport: every call is a real JSON-RPC round trip through `handle`,
    which is what an agent framework does over HTTP or stdio. The transcript is kept for the UI."""

    def __init__(self):
        self.transcript: list[dict] = []
        self._id = 0

    def request(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        res = handle(json.loads(json.dumps(req)))
        self.transcript.append({"request": req, "response": res})
        if "error" in res:
            raise ValueError(res["error"]["message"])
        return res["result"]
