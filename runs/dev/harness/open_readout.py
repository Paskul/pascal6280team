"""Route B opening readout (privileged labels, analysis only) on episodes common to all runs: first attempt on the
reference's first box / on a tall box, its grasp success, step of the first attempt, first placement ref/tall, first
placement step, boxes, and the trace's opening-move events.  usage: open_readout.py RUN.jsonl [RUN.jsonl ...]"""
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
    c = Counter(); steps, psteps, boxes = [], [], []
    for k in common:
        r = run[k]; ref = r['ref_order']; objs = r['objects']
        boxes.append(r['placed'])
        a = [x for x in attempts(r) if not x['artifact']]
        if a:
            c['n_att'] += 1
            c['fa_ref'] += a[0]['obj'] == ref[0]; c['fa_tall'] += objs[a[0]['obj']]['size'][2] > .07
            c['fa_ok'] += a[0]['ok']; c['fa_ref_ok'] += a[0]['ok'] and a[0]['obj'] == ref[0]
            steps.append(a[0]['step'])
        pl = [e for e in r['events'] if e['event'] == 'placement']
        if pl:
            c['n_pl'] += 1; c['fp_ref'] += pl[0]['object'] == ref[0]; c['fp_tall'] += objs[pl[0]['object']]['size'][2] > .07
            psteps.append(pl[0]['step'])
        for t in r.get('trace', []):
            if 'om' in t:
                c['om:' + t['om']] += 1
    n = len(common)
    print(f"{os.path.basename(p).replace('.jsonl', ''):18s} boxes {np.mean(boxes):.2f} | first attempt: on ref box {c['fa_ref'] / n:.2f} tall {c['fa_tall'] / n:.2f} "
          f"grasp ok {c['fa_ok'] / max(1, c['n_att']):.2f} (ref & ok {c['fa_ref_ok'] / n:.2f}) median step {np.median(steps):.0f} | "
          f"first placement: ref {c['fp_ref'] / max(1, c['n_pl']):.2f} tall {c['fp_tall'] / max(1, c['n_pl']):.2f} "
          f"median step {np.median(psteps) if psteps else float('nan'):.0f} ({c['n_pl']} eps) | om {dict((k, v) for k, v in c.items() if k.startswith('om'))}")
