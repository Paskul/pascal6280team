"""Route-B mechanism readout on episodes common to all runs (privileged labels for outcomes, analysis only): trace
events per episode (stage moves by reason, place moves, escapes, carry jumps) and event outcomes per episode
(attempts, grasp success, lifts, placements, drops, collapses, failed releases near the tower).
usage: b_readout.py RUN.jsonl [RUN.jsonl ...]"""
import json, os, sys
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if 'scene' in r and 'events' in r:
            out[(r['scene'], r['sample_seed'])] = r
    return out


runs = [load(p) for p in sys.argv[1:]]
common = sorted(set.intersection(*[set(r) for r in runs]))
print(f'{len(common)} common episodes')
for p, run in zip(sys.argv[1:], runs):
    tr, ev = Counter(), Counter()
    boxes = []
    for k in common:
        r = run[k]
        boxes.append(r['placed'])
        for t in r.get('trace', []):
            if 'sm' in t:
                tr['sm:' + (t.get('why') or '?') + ':' + t['sm']] += 1
            for key in ('pm', 'fm', 'rt', 'om', 'pf'):
                if key in t:
                    tr[f'{key}:{t[key]}'] += 1
            if t.get('esc') == 'probe':
                tr['escape'] += 1
        at = [a for a in attempts(r) if not a['artifact']]
        ev['attempts'] += len(at); ev['grasp ok'] += sum(a['ok'] for a in at)
        for e in r['events']:
            ev[e['event']] += 1
        gx, gy = r['goal_xy']
    n = len(common)
    name = os.path.basename(p).replace('.jsonl', '')
    print(f"{name:18s} boxes {np.mean(boxes):.2f} | attempts {ev['attempts'] / n:.2f} grasp {ev['grasp ok'] / max(1, ev['attempts']):.2f} "
          f"lifts {(ev['lift'] + ev['regrasp']) / n:.2f} placements {ev['placement'] / n:.2f} drops {ev['drop'] / n:.2f} "
          f"collapses {ev['collapse'] / n:.2f}")
    print('   trace/ep:', {k: round(v / n, 2) for k, v in sorted(tr.items())})
