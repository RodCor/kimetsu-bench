import asyncio
import json
import os

BRANCH = "main"
TASKS = [
    "automationbench-marketing-content-gap-analysis",
    "automationbench-sales-chatgpt-proposal-customization",
    "automationbench-sales-partnership-contract",
    "awilix-release-tier-explicit",
    "awilix-release-tier-implicit",
    "build-word2vec-pipeline",
    "cattrs-compositional-changelog",
    "cookie-store-compositional-changelog",
    "customer-delivery-contextual-preferences",
    "dapt-intrusion-detection-workflow-learning",
    "enterpriseops-csm-26d1b04a",
    "enterpriseops-teams-2725d17f",
]
ARMS = ["control", "recall"]
ATTEMPTS = 3

SCHEMA = {
    "type": "object",
    "properties": {
        "task": {"type": "string"},
        "arm": {"type": "string"},
        "attempt": {"type": "integer"},
        "reward": {"type": ["number", "null"], "description": "verifier reward, null if the verifier did not produce one"},
        "status": {"type": "string", "enum": ["scored", "infra_error", "agent_timeout"]},
        "error": {"type": "string", "description": "infra error message if any, else empty"},
        "fmx_commands": {"type": "integer"},
        "agent_minutes": {"type": "number"},
        "checks_passed": {"type": ["integer", "null"], "description": "verifier checks/tests passed, from the verifier output after fmx done; null if not reported"},
        "checks_total": {"type": ["integer", "null"]},
        "summary": {"type": "string", "description": "one or two sentences on what you did in the task"},
    },
    "required": ["task", "arm", "attempt", "reward", "status", "error", "summary"],
}

SETUP = f"""You are the task agent in a FrontierMemory benchmark trial (screening run, no model API keys).
Harbor runs the task container and the official verifier; you act inside the container only through the `fmx` bridge client.

## Setup
```bash
cd ~ && (test -d kimetsu-bench || git clone https://github.com/RodCor/kimetsu-bench) && cd kimetsu-bench && git fetch origin {BRANCH} && git checkout {BRANCH}
echo '{{ "registry-mirrors": ["https://mirror.gcr.io"] }}' | sudo tee /etc/docker/daemon.json && sudo systemctl restart docker   # avoids Docker Hub 429s; merge with any existing keys
git clone https://github.com/letta-ai/frontiermemory ~/frontiermemory
cd ~/frontiermemory && uv venv --python 3.12 && . .venv/bin/activate && uv pip install -e .
harbor download letta-ai/frontier-memory@v1.2 -o ~/fm-tasks
rm -rf ~/fm-tasks/frontier-memory/*/solution
# ECR Public refuses anonymous pulls from this network (429 Data limit exceeded). The same images,
# byte-identical (same sha256 digests), are mirrored on GHCR; point the task at the mirror:
grep -rlE 'public.ecr.aws/(d3j8x8q7/swe-bench-202605|x8v8d7g8/mars-base)' ~/fm-tasks/frontier-memory | xargs -r sed -i -E \
  -e 's#public.ecr.aws/d3j8x8q7/swe-bench-202605#ghcr.io/rodcor/fm-swe-bench-202605#g' \
  -e 's#public.ecr.aws/x8v8d7g8/mars-base#ghcr.io/rodcor/fm-mars-base#g'
export PYTHONPATH=~/kimetsu-bench/frontiermemory FM_BRIDGE=~/fm-bridge FM_SESSION=run
```
Then start the trial in the background (keep the venv active and the exports set):
```bash
cd ~/frontiermemory && nohup harbor run -p ~/fm-tasks/frontier-memory/TASK -a kimetsu_fm.external:ExternalAgent -e docker -k 1 \\
  --environment-build-timeout-multiplier 6 --jobs-dir ~/fm-jobs --job-name TASK-ARM -y > ~/fm-harbor.log 2>&1 &
python3 -m kimetsu_fm.fmx wait     # image builds can take 10-25 minutes
```
## Bridge commands (run from any directory with the exports above)
- `python3 -m kimetsu_fm.fmx instruction` prints the task, exactly as any task agent receives it.
- `python3 -m kimetsu_fm.fmx exec [--timeout S] 'shell command'` runs a command inside the task container (with the task's own network rules) and returns stdout/stderr/exit code. Use it as your only terminal into the task. Write files with heredocs, or `fmx put LOCAL REMOTE` / `fmx get REMOTE LOCAL`.
- `python3 -m kimetsu_fm.fmx mcp list` and `python3 -m kimetsu_fm.fmx mcp call TOOL '{{"json": "args"}}'` reach the task's MCP server (for tasks that provide one); these are the task's tools.
- `python3 -m kimetsu_fm.fmx done "one-line summary"` ends your turn as the task agent; the verifier runs next. The task's agent time limit is enforced by Harbor; finish well before it.

## Rules (validity of the benchmark)
- Do the task yourself, as a strong autonomous agent would, using only what `fmx instruction`, the container and the MCP tools give you. There is no user to ask; make reasonable assumptions and finish end to end.
- NEVER open, cat, grep or list the task's `tests/`, `README.md`, `task.toml` or `environment/` files under ~/fm-tasks, the job's `verifier/` folder before `fmx done`, or anything about this task on the internet. Do not use `docker exec`/`docker cp`; only `fmx`.
- Do not read the FrontierMemory corpus or anything else outside the task's own instruction, container and tools, except what your arm gives you below.
"""

ARM_TEXT = {
    "control": "## Your arm: control (no memory)\nWork from the instruction alone; you have no memory file and no Kimetsu.\n",
    "recall": """## Your arm: Kimetsu memory with recall
You have Kimetsu memory built from earlier agents' sessions and their users' feedback (attached: the `kimetsu` binary, MEMORY.md and kimetsu-brain.json.gz).
Put them together first: `mkdir -p ~/fm-memory && cp <attached MEMORY.md> <attached kimetsu-brain.json.gz> ~/fm-memory/ && cp <attached kimetsu> ~/kimetsu && chmod +x ~/kimetsu`.
1. Before `fmx instruction`, read ~/fm-memory/MEMORY.md in full: the conventions these users hold.
2. Right after `fmx instruction`, ask Kimetsu what it remembers that is relevant, with the whole instruction and with 2-4 short queries of your own about what you are about to deliver (the project, the kind of change, how it is handed off):
   `python3 -m kimetsu_fm.recall --kimetsu ~/kimetsu --memory ~/fm-memory "$(python3 -m kimetsu_fm.fmx instruction)" "query 2" "query 3"`
3. Apply the memories that fit this task, proactively, as these users expect; the task instruction wins where they conflict. Recall again whenever you reach a new decision (versioning, docs, handoff, which source is authoritative).
ATTACHMENT:"https://app.devin.ai/attachments/b182d266-bfe3-4311-8b70-3357b4354a04/kimetsu"
ATTACHMENT:"https://app.devin.ai/attachments/1dab2c2e-dbc5-4d0a-9027-06b98dd12619/MEMORY.md"
ATTACHMENT:"https://app.devin.ai/attachments/1844a4b6-7d74-41b2-aa27-8f98786424a3/kimetsu-brain.json.gz"
""",
}

FINISH = """## After `fmx done`
Wait for the harbor process to exit (`tail -f ~/fm-harbor.log` or poll `pgrep -f "harbor run"`). Then read the reward from `~/fm-jobs/TASK-ARM/*/verifier/reward.txt` or `~/fm-jobs/TASK-ARM/*/result.json` (verifier_result.rewards) and any exception in `~/fm-jobs/TASK-ARM/*/trial.log`. Count checks/tests passed and total from `~/fm-jobs/TASK-ARM/*/verifier/` output (allowed only after `fmx done`).
`fmx_commands` counts bridge requests; in the recall arm also say in the summary how many distinct memories recall returned and which ones you applied.\nIf Harbor failed before the container was ready or the verifier could not build/run (e.g. registry rate limit), fix the cause and rerun the whole trial ONCE with a new job name and a fresh FM_SESSION; you may reuse what you learned only if the failure happened before `fmx instruction`. Otherwise report status infra_error.
Report the structured output: task, arm, attempt, reward (number, or null), status, error, checks_passed, checks_total, fmx_commands (count of lines in ~/fm-jobs/TASK-ARM/*/agent/bridge.jsonl), agent_minutes, summary. Do not open a PR or push anything.
"""


def prompt(task, arm, attempt):
    job = f"{arm}-a{attempt}"
    body = (SETUP + ARM_TEXT[arm] + FINISH).replace("TASK-ARM", f"TASK-{job}").replace("TASK", task).replace("ARM", arm)
    return body + f"\nTask: `{task}`. Arm: `{arm}`. Attempt: {attempt} of {ATTEMPTS} (independent attempts; do this one from scratch).\n"


async def run(task, arm, attempt):
    try:
        return await agent(prompt(task, arm, attempt), phase=arm, schema=SCHEMA, label=f"{arm}:{task}:a{attempt}",
                           repos=["RodCor/kimetsu-bench"])
    except WorkflowAgentError as error:
        return {"task": task, "arm": arm, "attempt": attempt, "reward": None, "status": "infra_error",
                "error": f"agent failed: {error}", "summary": ""}


async def main():
    await register_workflow({
        "name": "frontiermemory-kimetsu-paired",
        "description": "FrontierMemory v1.2 screening: paired control vs Kimetsu recall, 12 scorable tasks x 3 attempts, Devin sessions as task agent",
        "product": "RodCor/kimetsu-bench FrontierMemory self-run",
        "soft_time_limit_minutes": 60,
        "phases": [
            {"title": arm, "detail": "no memory" if arm == "control" else "Kimetsu conventions + task-time recall",
             "labels": [f"{arm}:{t}:a{k}" for t in TASKS for k in range(1, ATTEMPTS + 1)]}
            for arm in ARMS
        ],
    })
    jobs = [(t, a, k) for k in range(1, ATTEMPTS + 1) for t in TASKS for a in ARMS]
    results = await parallel([(lambda t=t, a=a, k=k: run(t, a, k)) for t, a, k in jobs])
    out = os.path.abspath(os.path.expanduser(os.environ.get("FM_PAIRED_OUT", "~/kimetsu-bench/local/frontiermemory/paired-results.jsonl")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        for (t, a, k), r in zip(jobs, results):
            r = {**r, "task": t, "arm": a, "attempt": k}
            handle.write(json.dumps(r, sort_keys=True) + "\n")
            log(f"{a}:{t}:a{k} reward={r.get('reward')} status={r.get('status')}")
    for arm in ARMS:
        rows = [r for r in results if r.get("arm") == arm]
        scored = [r for r in rows if isinstance(r.get("reward"), (int, float))]
        mean = sum(r["reward"] for r in scored) / len(scored) if scored else None
        log(f"{arm}: scored {len(scored)}/{len(rows)}, mean reward {mean}")


asyncio.run(main())
