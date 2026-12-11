"""Harbor agent that hands the task container to an outside agent through a file bridge.

The outside agent (for example a Devin session) never needs a model API key: it reads
the instruction, sends shell commands with ``fmx`` and finishes with ``fmx done``.
Harbor's own verifier then scores the container exactly as for any other agent.

Bridge layout (``--ak bridge_dir=...`` or ``FM_BRIDGE``, default ``./fm-bridge``)::

    <bridge>/<session>/instruction.md   task instruction (written by this agent)
    <bridge>/<session>/mcp.json         MCP servers the task provides (used by ``fmx mcp``)
    <bridge>/<session>/READY            the container is up and accepting commands
    <bridge>/<session>/cmd/<id>.json    request from fmx
    <bridge>/<session>/out/<id>.json    result for fmx
    <bridge>/<session>/DONE             outside agent finished; the verifier runs next
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import override

from pydantic import Field

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

POLL_SEC = 0.2
MAX_OUTPUT = 200_000


class ExternalOptions(AgentOptions):
    bridge_dir: str | None = None
    session: str | None = None
    default_timeout: int = Field(default=600, gt=0)


def clip(text: str | None) -> str:
    text = text or ""
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n... [{len(text) - MAX_OUTPUT} chars clipped] ...\n{text[-half:]}"


class ExternalAgent(BaseAgent):
    capabilities = AgentCapabilities(mcp_servers=True)
    options_model = ExternalOptions
    options: ExternalOptions

    @staticmethod
    @override
    def name() -> str:
        return "external"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    def bridge(self) -> Path:
        root = Path(self.options.bridge_dir or os.environ.get("FM_BRIDGE") or "fm-bridge")
        session = self.options.session or os.environ.get("FM_SESSION") or self.logs_dir.parent.name
        return (root / session).resolve()

    async def handle(self, request: dict, environment: BaseEnvironment) -> dict:
        op = request.get("op", "exec")
        if op == "exec":
            result = await environment.exec(
                request["command"],
                cwd=request.get("cwd"),
                timeout_sec=int(request.get("timeout") or self.options.default_timeout),
                user=request.get("user"),
            )
            return {"stdout": clip(result.stdout), "stderr": clip(result.stderr), "return_code": result.return_code}
        if op == "put":
            await environment.upload_file(request["local"], request["remote"])
            return {"return_code": 0}
        if op == "get":
            await environment.download_file(request["remote"], request["local"])
            return {"return_code": 0}
        return {"return_code": 2, "stderr": f"unknown op {op!r}"}

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        bridge = self.bridge()
        (bridge / "DONE").unlink(missing_ok=True)  # a previous trial's session must not end this one
        for sub in ("cmd", "out"):
            (bridge / sub).mkdir(parents=True, exist_ok=True)
            for stale in (bridge / sub).iterdir():
                stale.unlink(missing_ok=True)
        (bridge / "instruction.md").write_text(instruction)
        servers = [{"name": s.name, "url": getattr(s, "url", None), "transport": getattr(s, "transport", None)}
                   for s in self.mcp_servers]
        (bridge / "mcp.json").write_text(json.dumps(servers, indent=2))
        (bridge / "READY").write_text(str(time.time()))
        self.logger.info("external agent bridge ready at %s", bridge)
        log = (self.logs_dir / "bridge.jsonl").open("a")
        commands = 0
        try:
            while not (bridge / "DONE").exists():
                pending = sorted((bridge / "cmd").glob("*.json"))
                if not pending:
                    await asyncio.sleep(POLL_SEC)
                    continue
                for path in pending:
                    try:
                        request = json.loads(path.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue  # still being written
                    started = time.time()
                    try:
                        response = await self.handle(request, environment)
                    except Exception as error:  # surface to the outside agent, keep serving
                        response = {"return_code": 1, "stderr": f"{type(error).__name__}: {error}"}
                    tmp = bridge / "out" / f"{path.stem}.tmp"
                    tmp.write_text(json.dumps(response))
                    tmp.rename(bridge / "out" / f"{path.stem}.json")
                    path.unlink(missing_ok=True)
                    commands += 1
                    log.write(json.dumps({"id": path.stem, "request": request, "return_code": response.get("return_code"),
                                          "sec": round(time.time() - started, 2)}) + "\n")
                    log.flush()
        finally:
            log.close()
            (bridge / "READY").unlink(missing_ok=True)
        context.metadata = {**(context.metadata or {}), "external_commands": commands,
                            "external_note": (bridge / "DONE").read_text().strip()[:2000]}
