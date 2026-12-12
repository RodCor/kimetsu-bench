import json, re, sys
from pathlib import Path

# The shard directory distill_workflow.py logs (its OUT); defaults to this checkout's local/.
DIR = Path(sys.argv[1] if len(sys.argv) > 1 else 'local/frontiermemory/convention-recall')
L = []
for shard in sorted(DIR.glob('shard-*.json')):
    number = int(shard.stem.split('-')[1])
    L += [{**x, 'shard': number} for x in json.loads(shard.read_text())['lessons']]
tok = lambda t: set(w for w in re.findall(r"[a-z0-9_/.-]+", t.lower()) if len(w) > 2)
L.sort(key=lambda x: -x['support'])
clusters = []
for x in L:
    tx = tok(x['text'])
    for c in clusters:
        if c['kind'] == x['kind'] or {c['kind'], x['kind']} <= {'convention', 'preference', 'command'}:
            j = len(tx & c['tok']) / max(1, len(tx | c['tok']))
            if j >= 0.55:
                c['support'] += x['support']; c['trajectories'] |= set(x['trajectories']); c['merged'].append(x['text']); c['shards'].add(x['shard'])
                break
    else:
        clusters.append({**x, 'tok': tx, 'trajectories': set(x['trajectories']), 'merged': [], 'shards': {x['shard']}})
out = open(DIR / 'lessons.jsonl', 'w')
for c in clusters:
    out.write(json.dumps({'text': c['text'], 'kind': c['kind'], 'support': c['support'], 'shards': len(c['shards']), 'trajectories': sorted(c['trajectories'])[:12]}) + '\n')
print(len(L), '->', len(clusters))
for c in clusters:
    if c['merged']: print(c['support'], len(c['shards']), c['text'][:90], '||', c['merged'][0][:70])
