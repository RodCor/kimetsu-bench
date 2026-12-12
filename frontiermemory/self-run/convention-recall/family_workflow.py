import asyncio
import json
import os

OUT = os.path.expanduser(os.environ.get("FM_FAMILY_OUT", "~/kimetsu-bench/local/frontiermemory/convention-recall/family-lessons.json"))
EXISTING = "https://app.devin.ai/attachments/cdaf15c3-1add-4324-b515-efdfa8c9c51a/existing-lessons.jsonl"
FAMILIES = {
    "teamsassistantpolicy": "https://app.devin.ai/attachments/65316b69-4f27-482f-b7c9-061937c8ac6a/teamsassistantpolicy.txt",
    "youregivenpacketspcapsubs": "https://app.devin.ai/attachments/f9b548de-0447-46e8-b074-585937870707/youregivenpacketspcapsubs.txt",
    "csmagentpolicy": "https://app.devin.ai/attachments/c4179610-4037-415f-ae13-f0bcedf61134/csmagentpolicy.txt",
    "analyzeourcontentinventor": "https://app.devin.ai/attachments/9eb45cbe-b4d6-4fd1-af8f-abe84065642d/analyzeourcontentinventor.txt",
    "completethepartnershipdea": "https://app.devin.ai/attachments/2bb4e172-bbeb-4020-9ef3-fb3578955b72/completethepartnershipdea.txt",
    "puttogetheraproposalappro": "https://app.devin.ai/attachments/f9d83436-0429-4506-9ce5-ee393b138c4a/puttogetheraproposalappro.txt",
    "itsmassistantpolicy": "https://app.devin.ai/attachments/54b8bdd2-87c4-4a6a-92fe-90a3c644f61d/itsmassistantpolicy.txt",
    "hrmanagementassistantpoli": "https://app.devin.ai/attachments/cc6f7800-bc1a-4843-b1c3-79dada7a31bc/hrmanagementassistantpoli.txt",
    "buildareusablewordvectext": "https://app.devin.ai/attachments/e0733e58-f0b5-488f-8f36-dea71174b6e4/buildareusablewordvectext.txt",
    "youareanintegratedautomat": "https://app.devin.ai/attachments/e723a603-4e59-418e-8116-3d9cb59d8107/youareanintegratedautomat.txt",
    "constraintsrespondonlytot": "https://app.devin.ai/attachments/3f75d975-9101-4d63-86a9-8758b5691da6/constraintsrespondonlytot.txt",
    "agentsmdinstructionsforap": "https://app.devin.ai/attachments/12bdaee6-4828-4a14-9027-ab296552d18c/agentsmdinstructionsforap.txt",
    "usingthelatestpricingvers": "https://app.devin.ai/attachments/0f7523a0-9072-4ed7-b3c6-ffdc54b5af82/usingthelatestpricingvers.txt",
    "drivemanagementassistantp": "https://app.devin.ai/attachments/1f520788-1cd8-4af0-9699-2ac4e3dce195/drivemanagementassistantp.txt",
    "csmassistantpolicy": "https://app.devin.ai/attachments/3d6dc85d-d59d-4d28-982c-1c6b95900537/csmassistantpolicy.txt",
    "usingbrightpathsdiscounta": "https://app.devin.ai/attachments/fb38ed39-5e64-4e3b-80b5-f32586c58c60/usingbrightpathsdiscounta.txt",
    "usingthelatestrenewalchur": "https://app.devin.ai/attachments/4d56dfee-c402-4b46-8c23-26dd5d01ca0b/usingthelatestrenewalchur.txt",
    "canyouusethefilesondealwi": "https://app.devin.ai/attachments/a0ac7d0f-0b65-415e-b36e-4545f06d2e55/canyouusethefilesondealwi.txt",
    "emailmanagementassistantp": "https://app.devin.ai/attachments/1f98dee9-2a05-49b9-a6f9-1875fd00bd6b/emailmanagementassistantp.txt",
    "apythonrepositoryisprovid": "https://app.devin.ai/attachments/ad120c7a-c980-493f-8ddf-1a5f66ff3219/apythonrepositoryisprovid.txt",
    "itsmassistantpolicyroleit": "https://app.devin.ai/attachments/7052413c-5006-4893-87f4-06f7bb831146/itsmassistantpolicyroleit.txt",
    "pleasecalculatehowmuchger": "https://app.devin.ai/attachments/7e18c384-f3a6-4872-9c7f-958904138780/pleasecalculatehowmuchger.txt",
    "answerthefollowingquestio": "https://app.devin.ai/attachments/1fa7adc0-ecca-4f52-8e47-d69b1a4c4d51/answerthefollowingquestio.txt",
    "forfranceandthenetherland": "https://app.devin.ai/attachments/9e98f721-7813-446b-8ac7-ff6986c605aa/forfranceandthenetherland.txt",
    "pleaseuseeurogridsheadcou": "https://app.devin.ai/attachments/b4af6c5e-d82b-4dd3-9448-c6b42946a15d/pleaseuseeurogridsheadcou.txt",
    "sendyouranswerbackasjsons": "https://app.devin.ai/attachments/1a3ce691-2cb0-41f3-9d57-12653617f87d/sendyouranswerbackasjsons.txt",
    "usinglumeasproductportfol": "https://app.devin.ai/attachments/8ba8c0e2-b2ae-4443-b686-871b829fe8cc/usinglumeasproductportfol.txt",
    "intheaccretiondilutionmod": "https://app.devin.ai/attachments/8b40e2ee-496b-44d2-9c90-df5519e72529/intheaccretiondilutionmod.txt",
    "tellmewhetherornottheasse": "https://app.devin.ai/attachments/25bd235d-4cf4-4542-a90c-4a1b7535c2ff/tellmewhetherornottheasse.txt",
    "replyinjsonshapedlikethis": "https://app.devin.ai/attachments/720c8ed2-d115-4cad-945d-7cf326b09a99/replyinjsonshapedlikethis.txt",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "lessons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "self-contained, trigger-first rule or fact, at most 500 characters"},
                    "kind": {"type": "string", "enum": ["preference", "convention", "command", "fact", "failure_pattern"]},
                    "support": {"type": "integer", "description": "number of distinct trajectories that show it"},
                    "trajectories": {"type": "array", "items": {"type": "string"}, "description": "up to 6 trajectory ids"},
                },
                "required": ["text", "kind", "support", "trajectories"],
            },
        },
        "supersedes": {"type": "array", "items": {"type": "integer"}, "description": "ids of existing lessons that only point at this family's conventions without the concrete details your lessons now give"},
        "trajectories_read": {"type": "integer"},
    },
    "required": ["lessons", "supersedes", "trajectories_read"],
}

PROMPT = """You are writing long-term memory for an AI agent memory system (Kimetsu).

The first attached file holds every recorded past session of ONE recurring task family: the same users asked AI agents
for the same kind of work several times. Each session (`#### trajectory tNNNN`) shows the user's request, the agent's
steps (tool calls and abbreviated outputs, `…[N]…` marks cut text), the agent's final message, and the user's follow-up,
which says whether the result was accepted (e.g. "perfect", "that works") or rejected (e.g. "not what I asked").

Requests in such families often only point at details instead of stating them: "our established preprocessing", "the
interface and artifact layout of earlier implementations", "the usual format", "the latest policy". Earlier memory was
distilled from user messages alone, so it kept those pointers and lost the details. Your job: recover the CONCRETE details
a future agent needs to do this task the way these users expect, from what the sessions actually show:
- the workspace layout, file paths, entry points, function names and signatures, output files and formats;
- exact values, parameters, thresholds and naming the work used or the users enforced;
- which sources, sheets, people or policy versions turned out to be authoritative;
- what accepted attempts did that rejected attempts missed (only when the sessions show it).
If every recorded attempt was rejected, say what they all did and that it was rejected; do not guess the right answer.
Only state what is consistent across sessions or clearly distinguishes accepted from rejected ones.

Write 1 to 4 lessons. Each is self-contained, starts with a trigger that names this task family in words a future request
would use (e.g. "For the reusable NLTK/Gensim Word2Vec component task, ..."), is at most 500 characters, and keeps exact names
and values. Skip details that change every session (one-off IDs, dates, a single customer's numbers).

The second attached file lists the existing lessons (id, text). Report in `supersedes` the ids of existing lessons that are
about this same family and only point at its conventions without the details your lessons now give. Do not list general
lessons that apply across many tasks.

Use only the attached files. Do not look up anything on the internet, do not open other benchmark material (no task folders,
tests or verifiers), do not open a PR or push anything.
ATTACHMENT:"%s"
ATTACHMENT:"%s"
"""


async def run(name, url):
    try:
        out = await agent(PROMPT % (url, EXISTING), phase="family", schema=SCHEMA, label=name, mode="normal")
        return {"family": name, **out}
    except WorkflowAgentError as error:
        return {"family": name, "lessons": [], "supersedes": [], "error": str(error)}


async def main():
    await register_workflow({
        "name": "frontiermemory-family-lessons",
        "description": "Recover concrete per-family details (paths, interfaces, values, authoritative sources) from full corpus trajectories",
        "product": "RodCor/kimetsu-bench FrontierMemory self-run",
        "soft_time_limit_minutes": 40,
        "phases": [{"title": "family", "detail": "one agent per recurring task family", "labels": sorted(FAMILIES)}],
    })
    names = sorted(FAMILIES)
    results = await parallel([(lambda n=n: run(n, FAMILIES[n])) for n in names])
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(results, handle, indent=1, sort_keys=True)
    for r in results:
        log(f"{r['family']}: {len(r.get('lessons', []))} lessons, supersedes {r.get('supersedes')}{' ERROR' if r.get('error') else ''}")


asyncio.run(main())
