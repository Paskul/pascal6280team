"""Mechanism readout for the opening approach (privileged, analysis only), on episodes common to all given runs:
share of episodes whose first grasp attempt / first placed box is the reference's first box, or a tall box.
usage: first_box.py RUN.jsonl [RUN.jsonl ...]"""
import json, os, sys
import numpy as np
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
    fa_ref = fa_tall = fp_ref = fp_tall = n_fp = 0
    boxes = []
    for k in common:
        r = run[k]; ref = r['ref_order']; objs = r['objects']
        boxes.append(r['placed'])
        a = [x for x in attempts(r) if not x['artifact']]
        if a:
            fa_ref += a[0]['obj'] == ref[0]; fa_tall += objs[a[0]['obj']]['size'][2] > .07
        pl = [e for e in r['events'] if e['event'] == 'placement']
        if pl:
            n_fp += 1; fp_ref += pl[0]['object'] == ref[0]; fp_tall += objs[pl[0]['object']]['size'][2] > .07
    n = len(common)
    print(f"{os.path.basename(p).replace('.jsonl', ''):24s} boxes {np.mean(boxes):.2f} | first attempt: ref {fa_ref / n:.2f} tall {fa_tall / n:.2f} | "
          f"first placement: ref {fp_ref / max(1, n_fp):.2f} tall {fp_tall / max(1, n_fp):.2f}")
