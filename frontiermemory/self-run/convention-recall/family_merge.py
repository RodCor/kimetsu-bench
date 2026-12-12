"""Fold family_workflow.py output into the lesson set: drop superseded pointer lessons, append the family lessons.

    python family_merge.py [dir]   # reads lessons.jsonl + family-lessons.json, writes lessons-family.jsonl
"""
import json
import sys
from pathlib import Path

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "local/frontiermemory/convention-recall")
lessons = [json.loads(line) for line in (DIR / "lessons.jsonl").read_text().splitlines() if line.strip()]
families = json.loads((DIR / "family-lessons.json").read_text())
drop = {i for family in families for i in family.get("supersedes", [])}
new = [
    {"text": x["text"], "kind": x["kind"], "support": x["support"], "trajectories": x["trajectories"][:12]}
    for family in families
    for x in family["lessons"]
]
merged = [x for i, x in enumerate(lessons) if i not in drop] + new
with open(DIR / "lessons-family.jsonl", "w") as out:
    for x in merged:
        out.write(json.dumps(x) + "\n")
print(len(lessons), "- superseded", sorted(drop), "+", len(new), "=", len(merged))
