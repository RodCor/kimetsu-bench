"""Task-time recall: query the Kimetsu memory built by ``build_memory`` with the task at hand.

Imports ``kimetsu-brain.json.gz`` from the memory directory into a cached local brain once,
then prints the memories Kimetsu ranks as relevant to each query (``kimetsu brain context``).
Standard library only.

    python -m kimetsu_fm.recall --kimetsu ./kimetsu --memory local/frontiermemory/memory \\
        "$(python -m kimetsu_fm.fmx instruction)" "release and versioning conventions"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from kimetsu_fm.build_memory import BRAIN_EXPORT
from kimetsu_fm.driver import kimetsu


def brain_for(binary: str, memory: Path) -> tuple[Path, dict[str, str]]:
    export = (memory / BRAIN_EXPORT).resolve()
    digest = hashlib.sha256(export.read_bytes()).hexdigest()[:16]
    brain = Path(tempfile.gettempdir()) / f"kimetsu-fm-recall-{digest}"
    env = {**os.environ, "KIMETSU_USER_BRAIN": "0", "HOME": str(brain / "home")}
    if not (brain / "READY").exists():
        shutil.rmtree(brain, ignore_errors=True)
        (brain / "home").mkdir(parents=True)
        for args in (["init", "--force"], ["brain", "import", str(export)]):
            result = kimetsu(binary, args, brain, env)
            if result.returncode != 0:
                raise RuntimeError(f"kimetsu {' '.join(args)} failed: {result.stderr.strip()}")
        (brain / "READY").touch()
    return brain, env


def recall(binary: str, memory: Path, query: str, budget: int) -> list[str]:
    binary = shutil.which(binary) or binary
    binary = str(Path(binary).resolve()) if os.sep in binary else binary
    brain, env = brain_for(binary, memory)
    result = kimetsu(binary, ["brain", "context", "--no-ambient", "--json", "--budget-tokens", str(budget), query],
                     brain, env)
    if result.returncode != 0:
        raise RuntimeError(f"kimetsu brain context failed: {result.stderr.strip()}")
    capsules = json.loads(result.stdout).get("capsules", [])
    return [excerpt["excerpt"] for capsule in capsules for excerpt in capsule.get("provenance", [])[:1]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kimetsu", required=True)
    parser.add_argument("--memory", type=Path, required=True, help="directory written by build_memory")
    parser.add_argument("--budget-tokens", type=int, default=2000)
    parser.add_argument("queries", nargs="+")
    args = parser.parse_args()
    seen: list[str] = []
    for query in args.queries:
        for text in recall(args.kimetsu, args.memory, query, args.budget_tokens):
            if text not in seen:
                seen.append(text)
    print("\n".join(f"- {text}" for text in seen) if seen else "(no relevant memory)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
