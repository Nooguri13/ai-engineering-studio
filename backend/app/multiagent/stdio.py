"""MCP stdio transport: newline-delimited JSON-RPC on stdin/stdout (logs go to stderr).
Run from backend/:  python -m app.multiagent.stdio"""
import json
import sys

from app.multiagent.mcp import PARSE_ERROR, handle


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            res = {"jsonrpc": "2.0", "id": None, "error": {"code": PARSE_ERROR, "message": "Parse error"}}
        else:
            res = handle(msg)
        if res is not None:
            sys.stdout.write(json.dumps(res) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
