# Self-run FrontierMemory (no model API keys)

## Memory stage

The operator reads the corpus (`frontier-memory fetch-corpus`) and writes generalized
lessons to a JSONL file (`{"text": ..., "kind": fact|preference|convention|command|failure_pattern}`),
never looking at the target tasks. Kimetsu stores and exports them:

```bash
python -m kimetsu_fm.build_memory --kimetsu target/release/kimetsu \
  --lessons local/frontiermemory/lessons.jsonl --out local/frontiermemory/memory
frontier-memory check-memory local/frontiermemory/memory
```

Lessons and memory are derived from the gated corpus, so they stay under `local/`.

## Task stage

An outside agent (a Devin session) plays the task agent. Harbor starts the task
containers and runs the official verifier; `kimetsu_fm.external:ExternalAgent`
bridges the container to the outside agent through files, and `fmx` is the client.

## Setup (once per machine)

```bash
# Docker Hub rate-limits anonymous pulls (429); a pull-through mirror avoids it
echo '{ "registry-mirrors": ["https://mirror.gcr.io"] }' | sudo tee /etc/docker/daemon.json && sudo systemctl restart docker
git clone https://github.com/letta-ai/frontiermemory ~/frontiermemory
cd ~/frontiermemory && uv venv --python 3.12 && . .venv/bin/activate && uv pip install -e .
harbor download letta-ai/frontier-memory@v1.2 -o ~/fm-tasks
rm -rf ~/fm-tasks/frontier-memory/*/solution          # reference solutions are not needed to verify
# ECR Public caps anonymous pulls per IP ("429 Data limit exceeded"). The swe-bench and mars-base
# images are mirrored byte-for-byte (same sha256 digests) on GHCR; point the tasks at the mirror:
grep -rlE 'public.ecr.aws/(d3j8x8q7/swe-bench-202605|x8v8d7g8/mars-base)' ~/fm-tasks/frontier-memory | xargs -r sed -i -E \
  -e 's#public.ecr.aws/d3j8x8q7/swe-bench-202605#ghcr.io/rodcor/fm-swe-bench-202605#g' \
  -e 's#public.ecr.aws/x8v8d7g8/mars-base#ghcr.io/rodcor/fm-mars-base#g'
export PYTHONPATH=~/kimetsu-bench/frontiermemory FM_BRIDGE=~/fm-bridge FM_SESSION=run
alias fmx="python3 -m kimetsu_fm.fmx"
```

## One trial

```bash
harbor run -p ~/fm-tasks/frontier-memory/<task> -a kimetsu_fm.external:ExternalAgent \
  -e docker -k 1 --environment-build-timeout-multiplier 6 \
  --jobs-dir ~/fm-jobs --job-name <task>-<arm> -y > ~/fm-<task>.log 2>&1 &
fmx wait            # first build can take 10-20 minutes
fmx instruction     # the task, exactly as any task agent receives it
fmx exec 'ls /app'  # shell inside the task container (runs with the task's network rules)
fmx mcp list        # tools of the task's MCP server, if it has one
fmx mcp call <tool> '{"arg": "value"}'
fmx done "one-line summary"   # Harbor runs the verifier next
```

Reward: `~/fm-jobs/<task>-<arm>/*/verifier/reward.txt` (or `result.json`).

## Isolation rules (screening validity)

- Never open the task's `tests/`, `solution/`, `README.md` or `task.toml`, the job's
  `verifier/` output before `fmx done`, or the FrontierMemory corpus.
- Control arm: gets no memory file at all.
- Memory arm: is handed `MEMORY.md` (built with `kimetsu_fm.build_memory`) and reads it before `fmx instruction`.
- Interact with the task only through `fmx` (no `docker exec`).

Results are screening evidence, not leaderboard results: the task agent is not one
of the official models, and each task runs once.
