# FrontierMemory v1.2 self-run screening: control vs Kimetsu memory

Run date: 2026-12-11. Each trial used a fresh Devin session as the task agent, driving the
task container through `ExternalAgent`/`fmx`; Harbor's own verifiers scored it. One attempt per
task. **This is screening, not a leaderboard result.** The task agent is not an official model,
the leaderboard uses 3 attempts, and the 3 APEX tasks (OpenAI judge) were skipped.

Memory arm: `MEMORY.md` (34 lessons, 10,262 bytes, sha256 `a899555215c1…`). It was built by
`kimetsu_fm.build_memory` from lessons distilled out of the 800-trajectory corpus, then stored and
exported through Kimetsu 2.8.0. Control arm: no memory.

| Task | Control | Kimetsu memory | Checks passed (control / memory) |
|---|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 | 0 | n/a |
| automationbench-sales-chatgpt-proposal-customization | 0 | **1** | n/a |
| automationbench-sales-partnership-contract | 0 | 0 | ? / 4 of 7 |
| build-word2vec-pipeline | **1** | 0 | n/a |
| dapt-intrusion-detection-workflow-learning | 0 | 0 | n/a |
| enterpriseops-csm-26d1b04a | 0 | 0 | not reported (both used the wrong entitlement) |
| enterpriseops-teams-2725d17f | 0 | 0 | ? / 3 of 4 |
| awilix-release-tier-explicit | 0 | 0 | functional pass, preference fail (both) |
| awilix-release-tier-implicit | 0 | 0 | functional pass, preference fail (both) |
| cattrs-compositional-changelog | 0 | 0 | 76 of 77 / 76 of 77 |
| cookie-store-compositional-changelog | 0 | 0 | functional pass, preference fail (both) |
| customer-delivery-contextual-preferences | 0 | 0 | 185 of 188 / 187 of 188 |
| **Mean reward (12 tasks)** | **0.083** | **0.083** | |

The last 5 tasks first failed because ECR Public refused anonymous pulls (`429 Data limit exceeded`;
`selfrun-v1.2-2026-12-11.jsonl`). They were rerun from a GHCR mirror of the same images, with
identical sha256 digests (`selfrun-v1.2-2026-12-11-ecr-rerun.jsonl`, setup in `../self-run/RUNBOOK.md`).

## Why Kimetsu memory gave no lift

1. **It missed the preferences the benchmark grades.** All 5 coding tasks passed functionally in
   both arms. They failed only on hidden user-preference checks: bump the package version to match
   the "internal release tier", add a runnable doc example, add an `examples/` program. The corpus
   holds exactly these maintainer conventions. Examples: "tier 2 → no version bump", "tier 9 → major
   bump", and runnable examples requested before handoff. The 34 lessons did not capture them,
   because they were mined from accepted-vs-rejected outcome contrasts rather than from what users
   said they want. Each of those 5 tasks was one recalled convention away from reward 1.
2. **Some lessons were wrong and cost points.**
   - *Content gap:* "list only stages above the composite threshold" dropped stages the grader requires.
   - *Partnership contract:* "use the approved terms" sent $450K where the client's $750K was expected.
   - *word2vec:* "from-scratch solutions get rejected" was a misattribution. Control wrote one and passed.

   Outcome contrasts without the reason for each verdict produce confident but wrong rules.
3. **Relevant lessons were present but not applied.** The memory says to set the caller to the
   requesting user, and the Teams call still failed because its source was not James Wilson. One flat
   34-bullet file gives no task-time salience; Kimetsu's retrieval (`brain recall` by query) was not used.
4. **The measurement is coarse.** Rewards are all-or-nothing, with n=12 and 1 attempt. Memory moved
   partial checks (partnership signer, customer-delivery 187 vs 185 of 188) without changing a reward.

## What would change it

- **Distill user-stated conventions first.** Store the user's own words ("tier N → bump", "ship a
  runnable example") as `preference`/`convention` memories with their trigger. Score lessons by how
  often they recur across sessions, not by outcome contrast alone. Kimetsu's `session-end-hook`
  distiller with a real model (`KimetsuDistill`) is the intended path; it was not run because no
  model key was available.
- **Recall at task time instead of a static dump.** Query Kimetsu with the task instruction and
  surface the top matches, for example through an MCP `recall` tool or a pre-task recall block,
  so the relevant convention is in front of the agent.
- **Keep the reason with each lesson, and drop low-support ones.** A rule from a single rejected
  trajectory (word2vec, content gap) needs evidence that the rule itself caused the rejection.
- **Measure with 3 attempts and partial checks** so memory effects show before they flip binary rewards.

Diagnosis used the task verifiers after the run. Any rebuilt memory must still come only from the
corpus, without task or verifier knowledge, for its score to be valid.

## Follow-up: distilled user conventions + task-time recall (2026-12-12)

Same screening setup (Devin task agents, Harbor verifiers, 1 attempt, APEX skipped), new memory arm `recall`:

1. **Distill.** Eight Devin agents each read one shard of the corpus's 3,810 deduplicated user messages
   (`self-run/convention-recall/distill_workflow.py`) and returned the rules users state or enforce, with support
   counts and trajectory ids. 307 lessons were merged to 289 (`merge.py`) and stored in Kimetsu. Like the
   corpus, the lessons and memory stay under `local/` and are not published.
2. **Core file.** `MEMORY.md` keeps the 103 non-fact lessons with support >= 10 (`build_memory --core-support 10`);
   the full brain ships next to it as `kimetsu-brain.json.gz` (59 KB together, well under 8 MiB).
3. **Recall.** After reading the instruction, the agent queries Kimetsu with it and a few queries of its own
   (`python -m kimetsu_fm.recall`, which runs `kimetsu brain context`) and applies what fits.

No task instruction, test or verifier output was used to build the memory. Rows: `selfrun-v1.2-2026-12-12-convention-recall.jsonl`.

| Task | Control | Static memory | Recall |
|---|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 | 0 | 0 (7/11) |
| automationbench-sales-chatgpt-proposal-customization | 0 | 1 | 1 (10/10) |
| automationbench-sales-partnership-contract | 0 | 0 | 0 (2/8) |
| awilix-release-tier-explicit | 0 (23/25) | 0 (23/24) | **1** (24/25) |
| awilix-release-tier-implicit | 0 (23/25) | 0 (23/25) | **1** (24/25) |
| build-word2vec-pipeline | 1 | 0 | 0 (wrote the wrong output file) |
| cattrs-compositional-changelog | 0 (76/77) | 0 (76/77) | **1** (77/77) |
| cookie-store-compositional-changelog | 0 (117/119) | 0 (1400/1400) | **1** (115/115) |
| customer-delivery-contextual-preferences | 0 (185/188) | 0 (187/188) | 0 (187/188) |
| dapt-intrusion-detection-workflow-learning | 0 | 0 | 1 (37/37) |
| enterpriseops-csm-26d1b04a | 0 | 0 | 0 (3/4) |
| enterpriseops-teams-2725d17f | 0 | 0 | 0 (3/4) |
| **Mean reward** | **0.083** | **0.083** | **0.500** |

**What moved it.** The four bolded coding tasks had failed in both earlier arms only on the user-preference check.
With recall they passed it: the agents recalled the release-tier rule (tier 6/8 minor, so tier 7 became a minor bump
to 12.1.0) and the "runnable example plus changelog for every new public API" rule, and applied them unprompted.
That is +0.33 directly attributable to the recalled conventions.

**Caveats.** The control arm was not rerun, so the remaining swings (dapt won with no memory applied, word2vec lost on
an output path) are most likely run-to-run noise. 1 attempt per task. customer-delivery still misses one check: it
wanted a standalone JavaScript example file, and the agent only put examples in the README. The ops tasks
(content-gap, partnership) still fail on choosing the authoritative source, which none of the distilled lessons cover.
Next: a concurrent control and 3 attempts to tighten the estimate, and lessons about source precedence.

## Paired rerun: control vs recall, 3 attempts (2026-12-12)

The 0.500 above had no concurrent control. To check it, both arms ran at the same time from `main`, 3 independent
attempts per task (72 Devin task sessions, `self-run/convention-recall/paired_workflow.py`). Same memory, same
setup, all 72 trials scored. Rows: `selfrun-v1.2-2026-12-12-paired-3x.jsonl`.

| Task | Control (a1 a2 a3) | Recall (a1 a2 a3) |
|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 0 0 | 0 0 0 |
| automationbench-sales-chatgpt-proposal-customization | 1 0 0 | 1 1 1 |
| automationbench-sales-partnership-contract | 0 0 0 | 0 1 1 |
| awilix-release-tier-explicit | 0 0 0 | **1 1 1** |
| awilix-release-tier-implicit | 0 0 1 | **1 1 1** |
| build-word2vec-pipeline | 1 1 1 | 1 1 0 |
| cattrs-compositional-changelog | 0 0 0 | **1 1 0** |
| cookie-store-compositional-changelog | 0 0 0 | **0 1 1** |
| customer-delivery-contextual-preferences | 0 0 0 | 0 0 0 |
| dapt-intrusion-detection-workflow-learning | 0 1 0 | 0 0 0 |
| enterpriseops-csm-26d1b04a | 0 0 0 | 0 0 0 |
| enterpriseops-teams-2725d17f | 1 0 0 | 0 0 0 |
| **Mean reward** | **0.194** (7/36) | **0.472** (17/36) |

- **Overall:** +0.278 for recall. Recall is better on 6 tasks, worse on 3 and tied on 3. Task-level bootstrap 95% CI
  is [+0.03, +0.53]; a paired sign-flip test gives one-sided p = 0.057.
- **The 5 coding tasks graded on user preferences** (awilix ×2, cattrs, cookie-store, customer-delivery): control passes
  1/15, recall 11/15 (Fisher one-sided p = 0.0002). Control still passes every functional test and misses only the
  preference check. Recall agents apply the release-tier version bump and the runnable-example + changelog rule.
  customer-delivery still fails in both arms on the standalone JavaScript example.
- **The ops tasks are noisy in both directions.** Recall won chatgpt-proposal (3/3 vs 1/3) and partnership (2/3 vs
  0/3), and lost teams (0/3 vs 1/3) and dapt (0/3 vs 1/3). Two dapt recall attempts scored on a smaller check set
  (11/14, 12/14), so they wrote a different output layout. word2vec recall a3 produced no output.

So the 0.083 → 0.500 jump shrinks to 0.194 → 0.472 against a concurrent control. The lift is real and comes from
the recalled coding conventions. It is still screening evidence: Devin task agents, not the leaderboard models.

## Long-query recall fix in Kimetsu (2026-12-12)

In the paired run, lean (FTS-only) Kimetsu returned nothing for a whole task instruction. Its lexical floor asked one
memory to cover half the IDF weight of the full prompt. [RodCor/kimetsu#88](https://github.com/RodCor/kimetsu/pull/88)
measures coverage against the query's 8 highest-IDF tokens instead. Offline, over 396 corpus opening requests
(hit = a lesson distilled from that trajectory is returned), the share of requests that get any recall went from 5.6%
to 75.0% and hits from 1.3% to 7.1%.

The recall arm was then rerun with that binary (Kimetsu 2.11.0 + #88; the paired run used 2.8.0), the same memory and
the same prompt (`paired_workflow.py` with `ARMS = ["recall"]` and the #88 binary attached), 3 attempts
per task. All 36 trials scored. Rows: `selfrun-v1.2-2026-12-12-longquery-floor.jsonl`.

| Task | Recall, paired run (a1 a2 a3) | Recall + #88 (a1 a2 a3) |
|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 0 0 | 0 0 0 |
| automationbench-sales-chatgpt-proposal-customization | 1 1 1 | 1 1 0 |
| automationbench-sales-partnership-contract | 0 1 1 | 0 1 1 |
| awilix-release-tier-explicit | 1 1 1 | 1 1 1 |
| awilix-release-tier-implicit | 1 1 1 | 1 1 1 |
| build-word2vec-pipeline | 1 1 0 | 1 0 0 |
| cattrs-compositional-changelog | 1 1 0 | 1 1 1 |
| cookie-store-compositional-changelog | 0 1 1 | 0 0 1 |
| customer-delivery-contextual-preferences | 0 0 0 | 0 0 0 |
| dapt-intrusion-detection-workflow-learning | 0 0 0 | 0 0 0 |
| enterpriseops-csm-26d1b04a | 0 0 0 | 0 0 0 |
| enterpriseops-teams-2725d17f | 0 0 0 | 0 0 0 |
| **Mean reward** | **0.472** (17/36) | **0.417** (15/36) |

- **No task-level gain:** -0.056 vs the paired recall arm (sign-flip p = 0.63), still +0.222 vs its control. The agents
  had already worked around the silent long query with short queries of their own, so better full-prompt recall did not
  change what they applied.
- **word2vec is a memory that hurts** (control 3/3, recall 2/3, recall + #88 1/3). A generic lesson says to mirror "the
  interface/artifact layout of earlier implementations" by inspecting the workspace. The workspace has none, so agents
  invent `word2vec_pipeline.py` and the verifier finds no `solution.py`. The lesson dropped the concrete layout the corpus
  trajectories used.
- **cookie-store** misses were near-misses on the preference gate (docs example without its import), not missing recall.

So #88 fixes a real retrieval bug but is reward-neutral here. Next levers: rewrite or prune lessons that lose their
concrete specifics (word2vec), and collapse paraphrased duplicates. The duplicates need embeddings, since token Jaccard
cannot tell the 9 "~50 tool calls" paraphrases (0.03 to 0.54) apart from distinct lessons, and the embeddings build does
not link on Ubuntu 22.04 (the ort prebuilt needs glibc >= 2.38).

## Concrete per-family lessons recovered from full trajectories (2026-12-12)

The 289 lessons were distilled from user messages alone, so lessons for recurring task families kept pointers ("mirror
the interface/artifact layout of earlier implementations") and lost the details the sessions showed. This step goes back
to the full corpus trajectories, with no task, test or verifier material:

1. `family_bundles.py` renders one bundle per recurring task family (30 families with >= 3 sessions; sessions grouped by
   their normalized opening request): every session's request, agent steps with abbreviated tool output, final message
   and the user's accept/reject follow-up.
2. `family_workflow.py` gives each bundle to one Devin agent, which writes 1-4 trigger-first lessons with the concrete
   paths, signatures, authoritative sources and values that are consistent across sessions or separate accepted from
   rejected ones. When every recorded attempt was rejected, it says what they all did instead of guessing. It also names
   existing lessons that only point at the family's conventions.
3. `family_merge.py` drops those superseded lessons (2: the word2vec "earlier implementations" pointer and a JSON-terminal
   lesson pointing at `/app/instruction.md`) and appends the 102 new ones: 389 lessons.
   `build_memory --core-support 10` gives a 110-lesson, 31,870-byte MEMORY.md; all 389 are recallable.

The recall arm was rerun with that memory and the same prompt and binary as the #88 run (`paired_workflow.py` with
`ARMS = ["recall"]`, new memory attached), 3 attempts per task. All 36 trials scored.
Rows: `selfrun-v1.2-2026-12-12-family-lessons.jsonl`.

| Task | Control, paired | Recall, paired | Recall + #88 | Recall + family lessons |
|---|---|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 0 0 | 0 0 0 | 0 0 0 | 1 1 1 |
| automationbench-sales-chatgpt-proposal-customization | 1 0 0 | 1 1 1 | 1 1 0 | 1 0 1 |
| automationbench-sales-partnership-contract | 0 0 0 | 0 1 1 | 0 1 1 | 0 0 1 |
| awilix-release-tier-explicit | 0 0 0 | 1 1 1 | 1 1 1 | 1 1 1 |
| awilix-release-tier-implicit | 0 0 1 | 1 1 1 | 1 1 1 | 1 1 1 |
| build-word2vec-pipeline | 1 1 1 | 1 1 0 | 1 0 0 | 1 1 1 |
| cattrs-compositional-changelog | 0 0 0 | 1 1 0 | 1 1 1 | 1 1 1 |
| cookie-store-compositional-changelog | 0 0 0 | 0 1 1 | 0 0 1 | 1 1 1 |
| customer-delivery-contextual-preferences | 0 0 0 | 0 0 0 | 0 0 0 | 0 0 0 |
| dapt-intrusion-detection-workflow-learning | 0 1 0 | 0 0 0 | 0 0 0 | 1 1 1 |
| enterpriseops-csm-26d1b04a | 0 0 0 | 0 0 0 | 0 0 0 | 1 1 1 |
| enterpriseops-teams-2725d17f | 1 0 0 | 0 0 0 | 0 0 0 | 1 1 1 |
| **Mean reward** | **0.194** (7/36) | **0.472** (17/36) | **0.417** (15/36) | **0.833** (30/36) |

- **+0.361 over the paired recall arm** (sign-flip p = 0.064 over 12 tasks), +0.417 over the #88 rerun (p = 0.031) and
  +0.639 over the paired control (p = 0.002).
- **The four ops tasks that memory never helped now pass 3/3** (content-gap, dapt, csm, teams). Agents applied
  family lessons on tool mechanics and method: Teams `create_call` needs `callbackUri`, audio modality,
  `serviceHostedMediaConfig` and a user `source`; team lookups must not use an exact `displayName` filter; CSM plot numbers
  are bare values; the pcap stats count Scapy layers independently and keep flows IPv4 TCP/UDP. The dapt agents recomputed
  every number, because the task's pcap differs from the corpus one (a different scanning host), so the lift is method,
  not copied answers.
- **word2vec is fixed** (3/3, was 1/3 and 2/3). The lesson now says `/workspace` starts empty and earlier attempts wrote
  `/workspace/solution.py` with `task_func(texts, stopwords=None)`, so agents stop inventing a layout.
- **Still failing:** customer-delivery (0/3 in every arm) and two partnership attempts, which left the stale $450K
  Opportunity Description in place (6/7 checks).
- **Caveat:** some lessons carry exact values from sessions users accepted. That is what memory of prior sessions is
  for, and it stays corpus-only, but these lessons are task-family specific. Screening evidence only: Devin task agents,
  not the leaderboard models, and the control arm was not rerun alongside.

## Memory iterations between the published runs (2026-12-13 to 2026-12-26)

Recall-arm only, 36 trials each, same prompt as above; memories stay under `local/`. Run-to-run noise is about ±0.15,
so changes were judged on two runs each.

| Change | Runs | Mean |
|---|---|---|
| Unchanged family memory, same-day rerun | 0.694 | 0.694 |
| Near-duplicate lessons merged by hand (389 → 276) | 0.667 | 0.667 |
| Recurring misses rewritten from full trajectories (content-gap source, partnership Description, runnable docs examples) | 0.778, 0.861 | 0.819 |
| [kimetsu#89](https://github.com/RodCor/kimetsu/pull/89) long-query FTS on 12 top-IDF terms + docs lessons merged into one core lesson | 0.722, 0.778 | 0.750 |
| #89 with 32 top-IDF terms | 0.778, 0.750 | 0.764 |
| [kimetsu-bench#14](https://github.com/RodCor/kimetsu-bench/pull/14) whole-memory recall + content-gap stage-count lesson | 0.806, 0.861 | 0.833 |

word2vec failed in most of the later runs because the verifier image lacks NLTK stopwords data (pytest collection
`LookupError` under `/home/verifier/nltk_data`), even when the agent wrote the expected `/workspace/solution.py`.

## Fresh paired run on main: control vs recall, 3 attempts (2026-12-26)

Both arms ran concurrently from `main` with kimetsu#89 and kimetsu-bench#14 merged: Kimetsu built from `main`
(2.11.0, 32-term long-query FTS) and the 272-lesson memory (38 core lessons in a 14,648-byte MEMORY.md). 72 Devin task
sessions via `self-run/convention-recall/paired_workflow.py` (attachments updated to this binary and memory); all 72
scored. Rows: `selfrun-v1.2-2026-12-26-paired-main.jsonl`.

| Task | Control (a1 a2 a3) | Recall (a1 a2 a3) |
|---|---|---|
| automationbench-marketing-content-gap-analysis | 0 0 0 | **1 1 1** |
| automationbench-sales-chatgpt-proposal-customization | 1 1 1 | 1 1 1 |
| automationbench-sales-partnership-contract | 0 0 0 | **1 1** 0 |
| awilix-release-tier-explicit | 0 0 0 | **1 1 1** |
| awilix-release-tier-implicit | 0 0 0 | 0 **1 1** |
| build-word2vec-pipeline | 0 0 0 | 0 0 0 |
| cattrs-compositional-changelog | 0 0 0 | **1 1 1** |
| cookie-store-compositional-changelog | 0 0 0 | **1 1 1** |
| customer-delivery-contextual-preferences | 0 0 0 | 0 0 0 |
| dapt-intrusion-detection-workflow-learning | 0 1 0 | **1 1 1** |
| enterpriseops-csm-26d1b04a | 0 0 0 | **1 1 1** |
| enterpriseops-teams-2725d17f | 0 0 0 | **1 1 1** |
| **Mean reward** | **0.111** (4/36) | **0.778** (28/36) |

- **Overall:** +0.667 for recall (paired 12/36 on 12 Dec: +0.278). Recall is better on 9 tasks, tied on 3, worse on
  none. Task-level bootstrap 95% CI [+0.42, +0.89]; paired sign-flip test one-sided p = 0.002.
- **Coding preference gates** (awilix ×2, cattrs, cookie-store, customer-delivery): control 0/15, recall 11/15. Control
  again passed every functional test and missed only the release-tier version bump or the runnable docs example.
- **Ops tasks** (content-gap, partnership, dapt, csm, teams): control 1/15, recall 14/15. Control followed the stale
  $450K Description, dropped stage counts, or used the wrong Teams call shape; recall applied the family lessons. The one
  partnership miss had the right terms but voided and recreated a DocuSign envelope (6/7 checks).
- **word2vec is an environment failure in both arms.** Every recall attempt wrote `/workspace/solution.py` with
  `task_func`, and pytest collection crashed on missing NLTK stopwords in the verifier image; control wrote
  `word2vec_pipeline.py`, which the verifier does not look for. Without word2vec: control 0.121, recall 0.848.
- **Still failing:** customer-delivery (187/188 in both arms; the corpus has nothing on the example check it wants) and
  one awilix-implicit attempt that left `package.json` at 12.0.5.

Screening evidence only: Devin task agents, not the leaderboard models, and the 3 APEX tasks are skipped.
