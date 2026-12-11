"""Run with the frontiermemory venv: PYTHONPATH=frontiermemory python -m pytest frontiermemory/tests"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kimetsu_fm.build_memory import load_lessons
from kimetsu_fm.driver import MAX_MEMORY_BYTES, render

ROOT = Path(__file__).resolve().parents[1]


def test_lessons_render_under_limit(tmp_path):
    path = tmp_path / "lessons.jsonl"
    path.write_text("\n".join(json.dumps({"text": f"lesson {i}", "kind": k})
                              for i, k in enumerate(["fact", "convention", "failure_pattern", "preference"])) + "\n\n")
    lessons = load_lessons(path)
    assert len(lessons) == 4
    text = render([{**l, "confidence": 0.85} for l in lessons], 800)
    assert text.startswith("# Memory")
    assert len(text.encode()) <= MAX_MEMORY_BYTES


def test_load_lessons_rejects_unknown_kind(tmp_path):
    bad = tmp_path / "l.jsonl"
    bad.write_text(json.dumps({"text": "x", "kind": "anti_pattern"}) + "\n")
    with pytest.raises(ValueError):
        load_lessons(bad)


class FakeEnv:
    def __init__(self):
        self.files = {}

    async def exec(self, command, cwd=None, timeout_sec=None, user=None):
        proc = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        return SimpleNamespace(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)

    async def upload_file(self, source, target):
        self.files[target] = Path(source).read_bytes()

    async def download_file(self, source, target):
        Path(target).write_bytes(self.files[source])


def fmx(bridge, *args):
    env = {**os.environ, "FM_BRIDGE": str(bridge), "FM_SESSION": "t", "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "kimetsu_fm.fmx", *args], capture_output=True, text=True, env=env, timeout=60)


def test_bridge_round_trip(tmp_path):
    pytest.importorskip("harbor")
    from kimetsu_fm.external import ExternalAgent

    logs = tmp_path / "logs"
    logs.mkdir()
    agent = ExternalAgent(logs_dir=logs, bridge_dir=str(tmp_path / "bridge"), session="t")
    context = SimpleNamespace(metadata=None)
    thread = threading.Thread(target=lambda: asyncio.run(agent.run("do the thing", FakeEnv(), context)))
    thread.start()
    assert fmx(tmp_path / "bridge", "wait", "--timeout", "30").returncode == 0
    assert fmx(tmp_path / "bridge", "instruction").stdout.strip() == "do the thing"
    result = fmx(tmp_path / "bridge", "exec", "echo out; echo err >&2; exit 3")
    assert (result.stdout, result.stderr, result.returncode) == ("out\n", "err\n", 3)
    src = tmp_path / "a.txt"
    src.write_text("hello")
    assert fmx(tmp_path / "bridge", "put", str(src), "/x").returncode == 0
    assert fmx(tmp_path / "bridge", "get", "/x", str(tmp_path / "b.txt")).returncode == 0
    assert (tmp_path / "b.txt").read_text() == "hello"
    assert fmx(tmp_path / "bridge", "mcp", "list").returncode != 0  # task has no MCP server
    assert fmx(tmp_path / "bridge", "done", "finished").returncode == 0
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert context.metadata["external_commands"] == 3
    assert context.metadata["external_note"] == "finished"
    assert len((logs / "bridge.jsonl").read_text().splitlines()) == 3
