"""Render one text bundle per recurring task family for family_workflow.py.

Earlier lessons were distilled from user messages alone and kept pointers ("the layout of earlier implementations")
without the details. A bundle holds every session of one family: requests, agent steps with abbreviated tool output,
final messages and user feedback, so an agent can recover the concrete paths, interfaces and values.

    python family_bundles.py <corpus inputs dir> <families.json> <out dir> [--min 3] [--cap 300000]

families.json maps a family key to its trajectory ids (sessions grouped by their normalized opening request). It is
derived from the gated corpus, so keep it and the bundles under local/. Standard library only.
"""
import argparse
import json
import os

T = 400


def sh(x, n=T):
    x = x if isinstance(x, str) else json.dumps(x)
    return x if len(x) <= n else x[:n // 2] + f" …[{len(x)}]… " + x[-n // 2:]


def render(IN, tid):
    p=IN+'/'+tid+('.jsonl' if os.path.exists(IN+'/'+tid+'.jsonl') else '.json')
    out=[]
    if p.endswith('.json'):
        d=json.load(open(p))
        if 'messages' in d:
            for m in d['messages']:
                for x in m.get('parts',[]):
                    if x.get('type')=='text': out.append(f"[{m['info']['role']}] "+sh(x['text'],T*3 if m['info']['role']=='user' else T))
                    elif x.get('type')=='tool': out.append(f"  TOOL {x.get('tool')}: "+sh(x.get('state',{}).get('input'))+"\n   => "+sh(x.get('state',{}).get('output','')))
        else:
            for s in d['steps']:
                if s.get('source')=='system': continue
                m=s.get('message'); m=m if isinstance(m,str) else json.dumps(m)
                if m.strip(): out.append(f"[{s['source']}] "+sh(m,T*3 if s['source']=='user' else T))
                for tc in s.get('tool_calls') or []:
                    out.append("  TOOL "+tc.get('function_name','')+': '+sh(tc.get('arguments')))
                obs=s.get('observation')
                if obs:
                    for r in obs.get('results',[]): out.append("   => "+sh(r.get('content')))
    else:
        for l in open(p):
            if not l.strip(): continue
            o=json.loads(l); t=o.get('type')
            if t in('user_message','agent_message'): out.append(f"[{t}] "+sh(o.get('text',''),T*3))
            elif t=='tool_call': out.append("  TOOL "+sh({k:v for k,v in o.items() if k!='type'}))
            elif t=='response_item':
                pl=o['payload']; pt=pl.get('type')
                if pt=='message' and pl.get('role') in('user','assistant'):
                    txt='\n'.join(x.get('text','') for x in pl.get('content',[]) if isinstance(x,dict))
                    if not txt.startswith('<environment'): out.append(f"[{pl['role']}] "+sh(txt,T*3 if pl['role']=='user' else T))
                elif pt in('function_call','custom_tool_call','local_shell_call'): out.append("  TOOL "+sh(pl.get('arguments') or pl.get('input') or pl.get('action')))
                elif pt in('function_call_output','custom_tool_call_output'): out.append("   => "+sh(pl.get('output')))
            elif t in('user','assistant') and not o.get('isSidechain'):
                c=o['message']['content']
                if isinstance(c,str): out.append(f"[{t}] "+sh(c,T*3)); continue
                for x in c:
                    if x.get('type')=='text': out.append(f"[{t}] "+sh(x['text'],T*3 if t=='user' else T))
                    elif x.get('type')=='tool_use': out.append("  TOOL "+x.get('name','')+': '+sh(x.get('input')))
                    elif x.get('type')=='tool_result': out.append("   => "+sh(x.get('content')))
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs")
    parser.add_argument("families")
    parser.add_argument("out")
    parser.add_argument("--min", type=int, default=3, help="smallest family to bundle")
    parser.add_argument("--cap", type=int, default=300_000, help="characters per bundle")
    parser.add_argument("--skip", nargs="*", default=["enrico"], help="keys that group by user, not by task")
    args = parser.parse_args()
    families = json.load(open(args.families))
    os.makedirs(args.out, exist_ok=True)
    keys = sorted((k for k, v in families.items() if len(v) >= args.min and k not in args.skip), key=lambda k: -len(families[k]))
    for key in keys:
        rendered = [(t, render(args.inputs, t)) for t in families[key]]
        per = max(6000, args.cap // len(rendered))
        parts = []
        for tid, text in rendered:
            if len(text) > per:
                text = text[:per // 2] + f"\n…[{len(text) - per} chars omitted]…\n" + text[-per // 2:]
            parts.append(f"{'#' * 20} trajectory {tid}\n{text}")
        with open(os.path.join(args.out, key + ".txt"), "w") as handle:
            handle.write("\n\n".join(parts))
        print(len(rendered), key)
    with open(os.path.join(args.out, "index.json"), "w") as handle:
        json.dump(keys, handle)


if __name__ == "__main__":
    main()
