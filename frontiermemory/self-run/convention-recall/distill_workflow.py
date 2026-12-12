import asyncio
import json
import os

OUT = os.path.expanduser(os.environ.get("FM_DISTILL_OUT", "~/kimetsu-bench/local/frontiermemory/convention-recall"))

URLS = [
    "https://app.devin.ai/attachments/0d115f62-7f25-4930-8fc5-e671de00fe54/user-messages-1.jsonl",
    "https://app.devin.ai/attachments/22ac5df1-dca6-4ef4-9666-d0f11d5c17ed/user-messages-2.jsonl",
    "https://app.devin.ai/attachments/ba55612a-07c0-49d8-9272-e0521e82310e/user-messages-3.jsonl",
    "https://app.devin.ai/attachments/79ce31c2-ca81-4f2f-ad98-de665b9b9d15/user-messages-4.jsonl",
    "https://app.devin.ai/attachments/8e3aed64-ed78-47f5-bbd4-a2fd78fac4c0/user-messages-5.jsonl",
    "https://app.devin.ai/attachments/b3eba256-a7f6-4942-8941-03ff470d4cc1/user-messages-6.jsonl",
    "https://app.devin.ai/attachments/6a08a2e9-75e5-462c-aded-f32f8e516502/user-messages-7.jsonl",
    "https://app.devin.ai/attachments/6635a101-d872-4527-a8a4-4b34ecc7c2b0/user-messages-8.jsonl",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "lessons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "self-contained imperative rule, starting with its trigger ('When ..., ...') if it is conditional"},
                    "kind": {"type": "string", "enum": ["preference", "convention", "command", "fact", "failure_pattern"]},
                    "support": {"type": "integer", "description": "number of distinct trajectories where users stated or enforced it"},
                    "trajectories": {"type": "array", "items": {"type": "string"}, "description": "up to 6 trajectory ids"},
                },
                "required": ["text", "kind", "support", "trajectories"],
            },
        },
        "messages_read": {"type": "integer"},
    },
    "required": ["lessons", "messages_read"],
}

PROMPT = """You are distilling long-term memory for an AI agent memory system (Kimetsu).

The attached JSONL file holds the messages that human users sent to AI agents across many past agent sessions
(software engineering, repository maintenance, customer-support and enterprise-ops tool work, data/ML pipelines, business automation).
Each line is {"traj": "<session id>", "text": "<one user message>"}. Several sessions often come from the same users and projects.

Goal: write the durable, reusable conventions and preferences these users hold, so that a future agent working for
the same users applies them proactively, before being told. Read the WHOLE file (all lines; use scripts to page through it, but read the text yourself, do not keyword-filter).

Extract:
- Rules users state as general or recurring: "my convention is...", "always/never...", "whenever...", "for any...", house style, the way they want work handed off, planned, committed, tested, documented, versioned or released.
- Conditional rules with their trigger and the concrete mapping when users give one (e.g. a value -> what to do for each value). Merge evidence across sessions into one complete rule.
- Implicit preferences users enforce repeatedly through corrections (they keep asking for the same missing thing at review time).
- Domain policies users apply when deciding which source, person, or instruction is authoritative, and what to do when instructions conflict.

Exclude: one-off task specifics (a single function name, a single bug), anything stated once that does not generalize, and generic advice any agent already follows.

Each lesson: one self-contained imperative sentence or two (no "the user" without saying which kind of user/project; keep concrete names, values, file locations and commands when users gave them), a Kimetsu kind
(preference = what users want; convention = project/house rule; command = an exact command; fact = durable fact about a project or system; failure_pattern = a mistake users repeatedly rejected and its fix),
support = number of distinct trajectories where it is stated or enforced, and up to 6 trajectory ids. Aim for quality over quantity: typically 25-70 lessons. Sort by support, highest first.

Use only the attached file. Do not look up anything on the internet, do not open other benchmark material, do not open a PR or push anything.
ATTACHMENT:"%s"
"""


async def distill(i, url):
    try:
        return await agent(PROMPT % url, phase="distill", schema=SCHEMA, label=f"distill-{i}")
    except WorkflowAgentError as error:
        log(f"distill-{i} failed: {error}")
        return {"lessons": [], "messages_read": 0, "error": str(error)}


async def main():
    await register_workflow({
        "name": "frontiermemory-kimetsu-convention-distill",
        "description": "Distill users' stated conventions and preferences from the FrontierMemory corpus user messages, 8 shards",
        "product": "RodCor/kimetsu-bench FrontierMemory memory stage",
        "soft_time_limit_minutes": 45,
        "phases": [{"title": "distill", "detail": "one shard of corpus user messages each", "labels": [f"distill-{i+1}" for i in range(len(URLS))]}],
    })
    results = await parallel([(lambda i=i, u=u: distill(i + 1, u)) for i, u in enumerate(URLS)])
    for i, r in enumerate(results):
        log(f"SHARD {i+1} lessons={len(r['lessons'])} read={r['messages_read']}")
        os.makedirs(OUT, exist_ok=True)
        log(f"wrote {OUT}/shard-{i+1}.json; merge with: python merge.py {OUT}")
        with open(os.path.join(OUT, f"shard-{i+1}.json"), "w") as handle:
            handle.write(json.dumps(r))


asyncio.run(main())
