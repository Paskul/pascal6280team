#!/usr/bin/env python
"""Grasp-attempt outcomes from privileged logs (analysis only).

usage: grasps.py RESULTS.jsonl [RESULTS2.jsonl ...]
An attempt (repo label `grasp_attempt`) succeeds if a `lift`/`regrasp` of the same object follows
before that attempt ends (`grasp_failure`). For every attempt: which box number it was for (number of
counted boxes at the time + 1), whether its object is the reference's next box, object material/size.
"""
import json
import sys
from collections import defaultdict

import numpy as np


def attempts(r):
    ev = r['events']
    objs = r['objects']
    count_tl = r['timeline']['count']
    ref = r['ref_order']
    out, open_ = [], {}
    placed_objs = []
    for e in ev:
        o = e['object']
        if e['event'] == 'grasp_attempt':
            k = min(len(count_tl) - 1, e['step'] // 5)
            n_count = count_tl[k]
            # reference "next box": first reference object not already counted/placed in the tower
            ref_next = next((x for x in ref if x not in placed_objs), None)
            open_[o] = dict(step=e['step'], obj=o, box=n_count + 1, ref_next=(o == ref_next),
                            material=objs[o]['material'], tall=objs[o]['size'][2] > .07,
                            width=round(objs[o]['size'][0] * 1000))
        elif e['event'] in ('lift', 'regrasp') and o in open_:
            a = open_.pop(o)
            a['ok'] = 1
            out.append(a)
        elif e['event'] == 'grasp_failure' and o in open_:
            a = open_.pop(o)
            a['ok'] = 0
            out.append(a)
        elif e['event'] == 'placement':
            placed_objs.append(o)
    return out


def table(rows, key, title):
    g = defaultdict(list)
    for a in rows:
        g[a[key]].append(a['ok'])
    print(f'  by {title}: ' + ', '.join(f'{k}: {np.mean(v):.2f} (n={len(v)})' for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))))


def main():
    for path in sys.argv[1:]:
        rs = [r for r in map(json.loads, open(path)) if 'events' in r]
        rows = [a for r in rs for a in attempts(r)]
        print(f'{path}: {len(rs)} episodes, {len(rows)} grasp attempts, success {np.mean([a["ok"] for a in rows]):.2f}')
        table(rows, 'box', 'box number')
        table([a for a in rows if a['box'] >= 2], 'ref_next', 'box>=2: is reference next box')
        table([a for a in rows if a['box'] == 1], 'ref_next', 'box 1: is reference box 1')
        table(rows, 'material', 'material')
        table(rows, 'tall', 'tall (85 mm)')
        table(rows, 'width', 'footprint mm')


if __name__ == '__main__':
    main()
