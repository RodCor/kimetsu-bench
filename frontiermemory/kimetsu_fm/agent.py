"""Harbor memory agent: Kimetsu's session-end distiller over the FrontierMemory corpus.

    frontier-memory generate-memory --corpus data/corpus/frontier-memory \\
        --harness kimetsu_fm.agent:KimetsuDistill -m anthropic/claude-opus-5-5 -e docker

The host's Linux ``kimetsu`` binary (``KIMETSU_BIN``, or ``--ak kimetsu_bin=``)
is uploaded during setup; the agent phase needs only the model API host.
Kimetsu makes plain Messages / Chat Completions calls, so no provider-hosted
web tools are available to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.models.agent.context import AgentContext
from pydantic import Field

REMOTE = "/opt/kimetsu-fm"
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


class KimetsuOptions(InstalledAgentOptions):
    kimetsu_bin: str | None = None
    concurrency: int = Field(default=4, gt=0)


class KimetsuDistill(BaseInstalledAgent):
    options_model = KimetsuOptions
    options: KimetsuOptions

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._provider, _, self._model = (self.model_name or "").partition("/")
        if self._provider not in KEY_ENV or not self._model:
            raise ValueError("kimetsu memory agent requires anthropic/<model> or openai/<model>")
        binary = self.options.kimetsu_bin or os.environ.get("KIMETSU_BIN")
        if not binary:
            raise ValueError("set KIMETSU_BIN or --ak kimetsu_bin=/path/to/linux/kimetsu")
        self._binary = Path(binary).expanduser().resolve()
        if not self._binary.is_file():
            raise ValueError(f"kimetsu binary not found: {self._binary}")
        self._binary_sha256 = hashlib.sha256(self._binary.read_bytes()).hexdigest()

    @staticmethod
    def name() -> str:
        return "kimetsu-distill"

    def version(self) -> str:
        return self._binary_sha256[:12]

    async def install(self, environment) -> None:
        await self.exec_as_root(environment, command=f"mkdir -p {REMOTE}")
        await environment.upload_file(self._binary, f"{REMOTE}/kimetsu")
        await environment.upload_file(Path(__file__).with_name("driver.py"), f"{REMOTE}/driver.py")
        await self.exec_as_root(environment, command=f"chmod 755 {REMOTE}/kimetsu && chmod 644 {REMOTE}/driver.py")

    async def run(self, instruction: str, environment, context: AgentContext) -> None:
        key_env = KEY_ENV[self._provider]
        key = self._get_env(key_env)
        if not key:
            raise ValueError(f"{key_env} is required")
        logs = str(self.environment_logs_dir)
        command = shlex.join([
            "python3", f"{REMOTE}/driver.py", "--kimetsu", f"{REMOTE}/kimetsu",
            "--provider", self._provider, "--model", self._model, "--key-env", key_env,
            "--logs", logs, "--concurrency", str(self.options.concurrency),
        ])
        failed = False
        try:
            await self.exec_as_agent(environment, command=command, cwd="/workspace", env={key_env: key})
        except BaseException:
            failed = True
            raise
        finally:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            for name in ("kimetsu-result.json", "harvest.jsonl", "kimetsu-export.json"):
                try:
                    await environment.download_file(f"{logs}/{name}", self.logs_dir / name)
                except Exception:
                    if not failed:
                        raise
            self.populate_context_post_run(context)

    def populate_context_post_run(self, context: AgentContext) -> None:
        path = self.logs_dir / "kimetsu-result.json"
        result = json.loads(path.read_text()) if path.is_file() else None
        context.metadata = {**(context.metadata or {}), "kimetsu": result,
                            "kimetsu_binary_sha256": self._binary_sha256}
