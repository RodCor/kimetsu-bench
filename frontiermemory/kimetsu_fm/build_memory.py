"""Self-run memory generation: record reviewed corpus lessons through Kimetsu, export MEMORY.md.

No model API key is needed. The lessons file is written by the operator (a Devin session)
after reading the FrontierMemory corpus; this script stores each lesson with
``kimetsu brain memory add-batch`` in an isolated brain, exports the active memories and
renders them with the same renderer the credentialed driver uses. Standard library only.

    python -m kimetsu_fm.build_memory --kimetsu target/release/kimetsu \
        --lessons local/frontiermemory/lessons.jsonl --out local/frontiermemory/memory --corpus-files 800
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from kimetsu_fm.driver import MAX_MEMORY_BYTES, kimetsu, render

BRAIN_EXPORT = "kimetsu-brain.json.gz"
KINDS = {"fact", "preference", "convention", "command", "failure_pattern"}


def load_lessons(path: Path) -> list[dict]:
    lessons = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if not str(entry.get("text", "")).strip():
            raise ValueError(f"{path}:{number}: lesson has no text")
        if entry.get("kind", "fact") not in KINDS:
            raise ValueError(f"{path}:{number}: unknown kind {entry.get('kind')!r}")
        lessons.append(entry)
    return lessons


def build(
    binary: str,
    lessons: Path,
    out: Path,
    corpus_files: int,
    brain: Path | None = None,
    core_support: int = 0,
) -> dict:
    entries = load_lessons(lessons)
    binary = shutil.which(binary) or binary
    binary = str(Path(binary).resolve()) if os.sep in binary else binary
    workdir = Path(tempfile.mkdtemp(prefix="kimetsu-fm-")) if brain is None else brain
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "home").mkdir(exist_ok=True)
        env = {**os.environ, "KIMETSU_USER_BRAIN": "0", "HOME": str(workdir / "home")}
        for args, stdin in ((["init", "--force"], None),
                            (["brain", "memory", "add-batch", "--json", "-"], "\n".join(json.dumps(e) for e in entries))):
            result = kimetsu(binary, args, workdir, env, stdin=stdin)
            if result.returncode != 0:
                raise RuntimeError(f"kimetsu {' '.join(args)} failed: {result.stderr.strip()}")
        export = workdir / "export.json"
        result = kimetsu(binary, ["brain", "export", str(export)], workdir, env)
        if result.returncode != 0:
            raise RuntimeError(f"kimetsu brain export failed: {result.stderr.strip()}")
        raw = export.read_bytes()
        memories = json.loads((gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw) or b"[]")
        core = {
            " ".join(e["text"].split())
            for e in entries
            if int(e.get("support", core_support)) >= core_support and e.get("kind") != "fact"
        } if core_support else None
        if core is not None:
            memories = [m for m in memories if " ".join(str(m.get("text", "")).split()) in core]
        text = render(memories, corpus_files)
        if core is not None:
            text = text.replace(
                "\n\n## ",
                f"\nThese are the {len(memories)} best-supported; recall the rest by task (kimetsu_fm.recall).\n\n## ",
                1,
            )
        out.mkdir(parents=True, exist_ok=True)
        (out / "MEMORY.md").write_text(text, encoding="utf-8")
        shutil.copyfile(export, out / BRAIN_EXPORT)
        return {"lessons": len(entries), "memories_exported": len(memories), "bytes": len(text.encode()),
                "under_limit": len(text.encode()) + len(raw) <= MAX_MEMORY_BYTES}
    finally:
        if brain is None:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kimetsu", required=True)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus-files", type=int, default=800)
    parser.add_argument(
        "--core-support",
        type=int,
        default=0,
        help="MEMORY.md keeps only non-fact lessons with at least this support; the rest stay recallable",
    )
    args = parser.parse_args()
    print(json.dumps(build(args.kimetsu, args.lessons, args.out, args.corpus_files, core_support=args.core_support)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
