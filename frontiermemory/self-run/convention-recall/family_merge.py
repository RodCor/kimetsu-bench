"""Fold family_workflow.py output into the lesson set: drop superseded pointer lessons, append the family lessons.

    python family_merge.py [dir]   # reads lessons.jsonl + family-lessons.json, writes lessons-family.jsonl

`supersedes` ids index existing-lessons.jsonl, the {id, text} snapshot family_workflow.py attached as EXISTING; keep it
in [dir]. Lessons are dropped by text, so a regenerated lessons.jsonl with a different order is still matched.
"""
import json
import sys
from pathlib import Path

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "local/frontiermemory/convention-recall")
lessons = [json.loads(line) for line in (DIR / "lessons.jsonl").read_text().splitlines() if line.strip()]
families = json.loads((DIR / "family-lessons.json").read_text())
snapshot = {}
for line in (DIR / "existing-lessons.jsonl").read_text().splitlines():
    if line.strip():
        entry = json.loads(line)
        snapshot[entry["id"]] = entry["text"]
drop = {snapshot[i] for family in families for i in family.get("supersedes", [])}
new = [
    {"text": x["text"], "kind": x["kind"], "support": x["support"], "trajectories": x["trajectories"][:12]}
    for family in families
    for x in family["lessons"]
]
kept = [x for x in lessons if x["text"] not in drop]
merged = kept + new
with open(DIR / "lessons-family.jsonl", "w") as out:
    for x in merged:
        out.write(json.dumps(x) + "\n")
print(len(lessons), "- superseded", len(lessons) - len(kept), "+", len(new), "=", len(merged))
