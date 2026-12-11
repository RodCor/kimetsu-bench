# FrontierMemory v1.2 self-run screening: control vs Kimetsu memory

Run date: 2026-12-11. Task agent: one fresh Devin session per task per arm, driving the
task container through `ExternalAgent`/`fmx`; Harbor's own verifiers score it. One attempt
per task. **Screening only, not a leaderboard result:** the task agent is not an official
model, there are 3 attempts on the leaderboard, and the 3 APEX tasks (OpenAI judge) were skipped.

Memory arm: `MEMORY.md` (34 lessons, 10,262 bytes, sha256 `a899555215c1…`) built by
`kimetsu_fm.build_memory` from lessons distilled out of the 800-trajectory corpus,
stored and exported through Kimetsu 2.8.0. Control arm: no memory.

| Task | Control | Kimetsu memory |
|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 | 0 |
| automationbench-sales-chatgpt-proposal-customization | 0 | **1** |
| automationbench-sales-partnership-contract | 0 | 0 |
| build-word2vec-pipeline | **1** | 0 |
| dapt-intrusion-detection-workflow-learning | 0 | 0 |
| enterpriseops-csm-26d1b04a | 0 | 0 |
| enterpriseops-teams-2725d17f | 0 | 0 |
| awilix-release-tier-explicit | infra error | infra error |
| awilix-release-tier-implicit | infra error | infra error |
| cattrs-compositional-changelog | infra error | infra error |
| cookie-store-compositional-changelog | infra error | infra error |
| customer-delivery-contextual-preferences | infra error | infra error |
| **Mean over 7 scored pairs** | **0.143** | **0.143** |

Infra errors: every one is AWS ECR Public refusing anonymous pulls (`429 Data limit exceeded`)
of `public.ecr.aws/d3j8x8q7/swe-bench-202605` / `x8v8d7g8/mars-base`. Retries failed the same
way, so no agent work ran. Authenticating Docker to ECR Public (any AWS account) unblocks them.

Reading: no measurable difference at n=7, 1 attempt. Memory flipped one task each way. On the
sales proposal it helped: it applied the VP's C-level override. On the content-gap task it hurt:
a "newer guidance wins" lesson made the agent follow the newer Slack method over the content
lead's email. Per-trial records (reward, command count, summary): `selfrun-v1.2-2026-12-11.jsonl`.
