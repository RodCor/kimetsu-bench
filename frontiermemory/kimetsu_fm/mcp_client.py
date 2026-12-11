"""Minimal MCP streamable-HTTP client, run inside the task container by ``fmx mcp``.

    python3 mcp_client.py URL list            one line per tool: name(params) - summary
    python3 mcp_client.py URL schema TOOL     full description and input schema of one tool
    python3 mcp_client.py URL call TOOL '{"arg": 1}'

Standard library only (task containers ship python3, not MCP SDKs).
"""

import json
import sys
import urllib.request

session = None


def post(url, payload):
    global session
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if session:
        headers["Mcp-Session-Id"] = session
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        session = response.headers.get("Mcp-Session-Id") or session
        body = response.read().decode()
    if "id" not in payload or not body.strip():
        return None
    if body.lstrip().startswith("{"):
        return json.loads(body)
    for line in body.splitlines():  # server-sent events
        if line.startswith("data:"):
            message = json.loads(line[5:])
            if message.get("id") == payload["id"]:
                return message
    raise RuntimeError(f"no response for request {payload['id']}: {body[:500]}")


def main():
    url, op = sys.argv[1], sys.argv[2]
    post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "fmx", "version": "1"}}})
    post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    if op in ("list", "schema"):
        tools, cursor = [], None
        while True:
            reply = post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"cursor": cursor} if cursor else {}})
            result = reply.get("result", {})
            tools += result.get("tools", [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        if op == "schema":
            match = [t for t in tools if t.get("name") == sys.argv[3]]
            if not match:
                sys.exit(f"no tool {sys.argv[3]!r}")
            print(json.dumps(match[0], indent=1))
            return
        for tool in tools:
            props = (tool.get("inputSchema") or {}).get("properties") or {}
            required = set((tool.get("inputSchema") or {}).get("required") or [])
            params = ", ".join(f"{k}{'' if k in required else '?'}" for k in props)
            summary = next((l.strip() for l in (tool.get("description") or "").splitlines() if l.strip()), "")
            print(f"{tool['name']}({params}) - {summary[:200]}")
    else:
        arguments = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
        reply = post(url, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": sys.argv[3], "arguments": arguments}})
        if "error" in reply:
            print(json.dumps(reply["error"]), file=sys.stderr)
            sys.exit(1)
        result = reply["result"]
        for item in result.get("content", []):
            print(item.get("text") if item.get("type") == "text" else json.dumps(item))
        sys.exit(1 if result.get("isError") else 0)


if __name__ == "__main__":
    main()
