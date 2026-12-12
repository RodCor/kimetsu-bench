# FrontierMemory adapters for Kimetsu

Adapters for [letta-ai/frontiermemory](https://github.com/letta-ai/frontiermemory) (v1.2).

| Module | What it does |
|---|---|
| `kimetsu_fm.agent:KimetsuDistill` | Credentialed memory agent: every corpus trajectory goes through `kimetsu brain session-end-hook` (Kimetsu's distiller), active memories are rendered to `/memory/MEMORY.md`. Needs `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. |
| `kimetsu_fm.build_memory` | Keyless memory stage: operator-written lessons are stored with `kimetsu brain memory add-batch` and exported with the same renderer. |
| `kimetsu_fm.external:ExternalAgent` + `kimetsu_fm.fmx` | Keyless task stage: Harbor hands the task container to an outside agent (e.g. a Devin session) through a file bridge; Harbor's own verifiers score it. |

Credentialed run (official models):

```bash
PYTHONPATH=frontiermemory frontier-memory generate-memory --corpus <corpus> --harness kimetsu_fm.agent:KimetsuDistill \
  -m anthropic/<model> --ak kimetsu_bin=/path/to/linux/kimetsu
```

Keyless self-run: see [self-run/RUNBOOK.md](self-run/RUNBOOK.md). Self-run results are
screening evidence, not leaderboard results.

Tests: `PYTHONPATH=frontiermemory python -m pytest frontiermemory/tests` (inside the frontiermemory venv).
