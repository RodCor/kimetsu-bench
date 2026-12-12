"""Client for the ExternalAgent file bridge. Standard library only.

    fmx wait                       block until the task container is ready
    fmx instruction                print the task instruction
    fmx exec [--cwd D] [--timeout S] CMD...   run a shell command in the task container
    fmx put LOCAL REMOTE           copy a file into the container
    fmx get REMOTE LOCAL           copy a file out of the container
    fmx mcp list [--server NAME]   list the tools of the task's MCP server (one line each)
    fmx mcp schema TOOL            full description and input schema of one tool
    fmx mcp call TOOL [JSON] [--server NAME]   call an MCP tool from inside the container
    fmx done [NOTE]                finish; Harbor runs the verifier next

The bridge is $FM_BRIDGE/$FM_SESSION (see external.py).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import uuid
from pathlib import Path


def bridge() -> Path:
    root = Path(os.environ.get("FM_BRIDGE", "fm-bridge"))
    session = os.environ.get("FM_SESSION")
    if session:
        return root / session
    ready = sorted(root.glob("*/READY"), key=lambda p: p.stat().st_mtime)
    if not ready:
        sys.exit(f"fmx: no ready session under {root}; set FM_SESSION or run `fmx wait`")
    return ready[-1].parent


def call(request: dict, wait_sec: float) -> dict:
    b = bridge()
    if (b / "DONE").exists():
        sys.exit("fmx: session already finished")
    rid = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}"
    tmp = b / "cmd" / f"{rid}.tmp"
    tmp.write_text(json.dumps(request))
    tmp.rename(b / "cmd" / f"{rid}.json")
    out = b / "out" / f"{rid}.json"
    deadline = time.time() + wait_sec
    while not out.exists():
        if time.time() > deadline:
            sys.exit(f"fmx: no answer after {wait_sec:.0f}s (request {rid})")
        time.sleep(0.1)
    return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fmx")
    sub = parser.add_subparsers(dest="op", required=True)
    w = sub.add_parser("wait")
    w.add_argument("--timeout", type=float, default=3600)
    sub.add_parser("instruction")
    e = sub.add_parser("exec")
    e.add_argument("--cwd")
    e.add_argument("--timeout", type=int, default=600)
    e.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("put")
    p.add_argument("local")
    p.add_argument("remote")
    g = sub.add_parser("get")
    g.add_argument("remote")
    g.add_argument("local")
    m = sub.add_parser("mcp")
    m.add_argument("mcp_op", choices=["list", "schema", "call"])
    m.add_argument("tool", nargs="?")
    m.add_argument("arguments", nargs="?", default="{}")
    m.add_argument("--server")
    m.add_argument("--timeout", type=int, default=600)
    d = sub.add_parser("done")
    d.add_argument("note", nargs="*")
    args = parser.parse_args(argv)

    if args.op == "wait":
        root = Path(os.environ.get("FM_BRIDGE", "fm-bridge"))
        pattern = f"{os.environ['FM_SESSION']}/READY" if os.environ.get("FM_SESSION") else "*/READY"
        deadline = time.time() + args.timeout
        while not list(root.glob(pattern)):
            if time.time() > deadline:
                sys.exit("fmx: container never became ready")
            time.sleep(1)
        print(bridge())
        return 0
    if args.op == "instruction":
        print((bridge() / "instruction.md").read_text())
        return 0
    if args.op == "done":
        (bridge() / "DONE").write_text(" ".join(args.note) or "done")
        return 0
    if args.op == "exec":
        command = " ".join(args.command).strip()
        if not command:
            parser.error("exec needs a command")
        result = call({"op": "exec", "command": command, "cwd": args.cwd, "timeout": args.timeout}, args.timeout + 120)
    elif args.op == "mcp":
        servers = json.loads((bridge() / "mcp.json").read_text())
        server = next((s for s in servers if args.server in (None, s["name"])), None)
        if not server or not server.get("url"):
            sys.exit(f"fmx: no MCP server {args.server or ''} in this task")
        if args.mcp_op in ("call", "schema") and not args.tool:
            parser.error(f"mcp {args.mcp_op} needs a tool name")
        json.loads(args.arguments)
        client = base64.b64encode((Path(__file__).parent / "mcp_client.py").read_bytes()).decode()
        argv = [server["url"], args.mcp_op] + ([args.tool, args.arguments] if args.mcp_op == "call" else [args.tool] if args.mcp_op == "schema" else [])
        quoted = " ".join("'" + a.replace("'", "'\\''") + "'" for a in argv)
        command = f"echo {client} | base64 -d > /tmp/.fmx_mcp.py && python3 /tmp/.fmx_mcp.py {quoted}"
        result = call({"op": "exec", "command": command, "timeout": args.timeout}, args.timeout + 120)
    elif args.op == "put":
        result = call({"op": "put", "local": str(Path(args.local).resolve()), "remote": args.remote}, 600)
    else:
        result = call({"op": "get", "remote": args.remote, "local": str(Path(args.local).resolve())}, 600)
    try:
        sys.stdout.write(result.get("stdout") or "")
        sys.stderr.write(result.get("stderr") or "")
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return int(result.get("return_code") or 0)


if __name__ == "__main__":
    sys.exit(main())
