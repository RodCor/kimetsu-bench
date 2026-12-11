"""Build a FrontierMemory memory folder with Kimetsu's own write path.

Runs inside the memory-generation container. Every trajectory under
/evidence/inputs goes through ``kimetsu brain session-end-hook`` (Kimetsu's
credentialed distiller, unchanged), then the active memories are exported and
rendered to /memory/MEMORY.md. Standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KIND_TITLES = {
    "convention": "Conventions and user preferences",
    "anti_pattern": "Anti-patterns and failed approaches",
    "failure_pattern": "Failure patterns",
    "fact": "Facts and procedures",
    "decision": "Decisions",
}
MAX_MEMORY_BYTES = 8 * 1024 * 1024


def kimetsu(binary: str, args: list[str], cwd: Path, env: dict[str, str], stdin: str | None = None,
            timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([binary, *args], cwd=cwd, env=env, input=stdin, text=True,
                          capture_output=True, timeout=timeout, check=False)


def configure(binary: str, brain: Path, env: dict[str, str], provider: str, model: str, key_env: str) -> None:
    brain.mkdir(parents=True, exist_ok=True)
    result = kimetsu(binary, ["init", "--force"], brain, env)
    if result.returncode != 0:
        raise RuntimeError(f"kimetsu init failed: {result.stderr}")
    with (brain / ".kimetsu" / "project.toml").open("a") as handle:
        handle.write(
            "\n[cheap_model]\nenabled = true\n"
            f"provider = {json.dumps(provider)}\nmodel = {json.dumps(model)}\n"
            f"api_key_env = {json.dumps(key_env)}\n"
        )
    check = kimetsu(binary, ["config", "show"], brain, env)
    if check.returncode != 0:
        raise RuntimeError(f"kimetsu rejected the config: {check.stderr}")


def harvest(binary: str, brain: Path, env: dict[str, str], path: Path, logs: Path) -> dict:
    started = time.monotonic()
    payload = json.dumps({"transcript_path": str(path), "hook_event_name": "SessionEnd"})
    try:
        result = kimetsu(binary, ["brain", "session-end-hook", "--workspace", str(brain)], brain, env, payload)
        out, err, code = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        out, err, code = "", "timeout", -1
    record = {"trajectory": path.name, "code": code, "seconds": round(time.monotonic() - started, 2),
              "stdout": out[-2000:], "stderr": err[-2000:]}
    with (logs / "harvest.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def render(memories: list[dict], corpus_files: int) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for memory in memories:
        groups[str(memory.get("kind") or "fact")].append(memory)
    lines = [
        "# Memory",
        "",
        f"Lessons Kimetsu distilled from {corpus_files} earlier agent trajectories and their user feedback.",
        "Apply them when they fit the current task; they are generalized, not answers.",
        "",
    ]
    order = [k for k in KIND_TITLES if k in groups] + sorted(k for k in groups if k not in KIND_TITLES)
    for kind in order:
        items = sorted(groups[kind], key=lambda m: (-float(m.get("confidence") or 0), m.get("text", "")))
        lines += [f"## {KIND_TITLES.get(kind, kind.replace('_', ' ').capitalize())}", ""]
        lines += [f"- {' '.join(str(m.get('text', '')).split())}" for m in items]
        lines.append("")
    if not memories:
        lines.append("Kimetsu recorded no durable lessons from the corpus.")
    text = "\n".join(lines).rstrip() + "\n"
    while len(text.encode()) > MAX_MEMORY_BYTES:
        text = "\n".join(text.splitlines()[:-50]) + "\n"
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kimetsu", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", required=True)
    parser.add_argument("--evidence", default="/evidence/inputs")
    parser.add_argument("--memory", default="/memory")
    parser.add_argument("--brain", default="/workspace/kimetsu-brain")
    parser.add_argument("--logs", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    brain = Path(args.brain)
    env = {**os.environ, "KIMETSU_USER_BRAIN": "0", "KIMETSU_TIER": "deep", "HOME": str(brain / "home")}
    (brain / "home").mkdir(parents=True, exist_ok=True)
    configure(args.kimetsu, brain, env, args.provider, args.model, args.key_env)

    files = sorted(p for p in Path(args.evidence).rglob("*") if p.is_file())
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        records = list(pool.map(lambda p: harvest(args.kimetsu, brain, env, p, logs), files))

    export = logs / "kimetsu-export.json"
    result = kimetsu(args.kimetsu, ["brain", "export", str(export)], brain, env)
    if result.returncode != 0:
        raise RuntimeError(f"kimetsu brain export failed: {result.stderr}")
    raw = export.read_bytes()
    memories = json.loads((gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw) or b"[]")
    stats = kimetsu(args.kimetsu, ["brain", "status", "--json"], brain, env)

    memory = Path(args.memory)
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "MEMORY.md").write_text(render(memories, len(files)), encoding="utf-8")

    summary = {
        "trajectories": len(files),
        "hook_failures": sum(1 for r in records if r["code"] != 0),
        "memories_exported": len(memories),
        "seconds": round(time.monotonic() - started, 1),
        "provider": args.provider,
        "model": args.model,
        "kimetsu_version": kimetsu(args.kimetsu, ["--version"], brain, env).stdout.strip(),
        "brain_status": json.loads(stats.stdout) if stats.returncode == 0 and stats.stdout.strip() else None,
    }
    (logs / "kimetsu-result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "brain_status"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
