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
from kimetsu_fm.driver import MAX_MEMORY_BYTES, render, transcript_messages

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
    (tmp_path / "bridge" / "t").mkdir(parents=True)
    (tmp_path / "bridge" / "t" / "DONE").write_text("previous trial")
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


def test_transcript_messages_reads_every_corpus_format(tmp_path):
    atif = tmp_path / "a.json"
    atif.write_text(json.dumps({"agent": {}, "steps": [
        {"source": "system", "message": "sys"},
        {"source": "user", "message": "fix it"},
        {"source": "agent", "message": "ok", "tool_calls": [{"function_name": "bash", "arguments": {"cmd": "ls"}}],
         "observation": {"results": [{"content": "file.txt"}]}}]}))
    assert transcript_messages(atif) == [("user", "fix it"), ("assistant", "ok"),
                                         ("assistant", '[tool bash] {"cmd": "ls"}'), ("tool", "file.txt")]
    opencode = tmp_path / "o.json"
    opencode.write_text(json.dumps({"info": {}, "messages": [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "hi"}]},
        {"info": {"role": "assistant"}, "parts": [{"type": "tool", "tool": "read", "state": {"input": "x", "output": "y"}}]}]}))
    assert transcript_messages(opencode) == [("user", "hi"), ("assistant", "[tool read] x"), ("tool", "y")]
    events = tmp_path / "e.jsonl"
    events.write_text("\n".join(json.dumps(e) for e in [
        {"type": "user_message", "text": "do\u2028it"},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "cc"}]}},
        {"type": "queue-operation", "operation": "x"}]) + "\nnot json\n")
    assert transcript_messages(events) == [("user", "do\u2028it"), ("assistant", "done"), ("assistant", "cc")]


def test_build_memory_accepts_relative_binary(tmp_path, monkeypatch):
    from kimetsu_fm import build_memory

    seen = {}

    def fake(binary, args, cwd, env, stdin=None, timeout=600):
        seen["binary"] = binary
        raise RuntimeError("stop")

    (tmp_path / "bin").mkdir()
    exe = tmp_path / "bin" / "kimetsu"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    lessons = tmp_path / "l.jsonl"
    lessons.write_text(json.dumps({"text": "x"}) + "\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_memory, "kimetsu", fake)
    with pytest.raises(RuntimeError):
        build_memory.build("bin/kimetsu", lessons, tmp_path / "out", 1)
    assert seen["binary"] == str(exe)


@pytest.mark.skipif(not os.environ.get("KIMETSU_BIN"), reason="set KIMETSU_BIN to a kimetsu binary")
def test_recall_returns_relevant_memory(tmp_path):
    from kimetsu_fm import build_memory, recall

    lessons = tmp_path / "l.jsonl"
    lessons.write_text("\n".join(json.dumps(e) for e in [
        {"text": "When a change has an internal release tier, bump the package version to match", "kind": "convention"},
        {"text": "Run pnpm lint:fix before handoff", "kind": "command"}]) + "\n")
    build_memory.build(os.environ["KIMETSU_BIN"], lessons, tmp_path / "mem", 1)
    assert (tmp_path / "mem" / build_memory.BRAIN_EXPORT).exists()
    found = recall.recall(os.environ["KIMETSU_BIN"], tmp_path / "mem", "this feature is release tier 7", 2000)
    assert any("release tier" in text for text in found)


def test_recall_memory_text_is_whole_lesson():
    from kimetsu_fm.recall import memory_text

    text = "For task X: " + "detail " * 80 + "final value 42."
    capsule = {"summary": f"repo:convention - [2026-12-24] {text}",
               "provenance": [{"excerpt": text[:256]}]}
    assert memory_text(capsule) == text
    assert memory_text({"summary": f"repo:convention - {text}"}) == text
    assert memory_text({"provenance": [{"excerpt": "short"}]}) == "short"
