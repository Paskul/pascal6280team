#!/usr/bin/env python
"""Per-escape outcomes from runs with trace=True: did a new peak follow, how soon, by escape order and stage.
usage: escape_stats.py ARM.jsonl [...]"""
import json
import sys
from collections import defaultdict

import numpy as np

H = 1795
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if '"scene"' in l]
    by_order, by_count, gaps, missed, why = defaultdict(list), defaultdict(list), [], 0, defaultdict(int)
    n_esc = 0
    for r in rows:
        st = r['stage_steps']
        tr = r.get('trace', []) or []
        probes = [t for t in tr if t.get('esc') == 'probe']
        retreats = [t for t in tr if t.get('esc') == 'retreat']
        for i, t in enumerate(retreats):
            n_esc += 1
            p = max((q for q in probes if q['k'] <= t['k']), key=lambda q: q['k'])
            s0 = 5 * t['k']
            nxt = [s for s in st if s > s0]
            ok = bool(nxt)
            by_order[min(i, 2)].append(ok)
            true_count = sum(s <= s0 for s in st)
            by_count[p.get('count', -1)].append(ok)
            missed += int(true_count > p.get('count', 0))
            why[p.get('why', 'timer')] += 1
            if ok:
                gaps.append(nxt[0] - s0)
            last = max([0] + [s for s in st if s <= s0])
    print(f'== {path.split("/")[-1]}: {len(rows)} episodes, {n_esc} escapes, triggers {dict(why)}')
    for k in sorted(by_order):
        v = by_order[k]; print(f'   escape #{k + 1}{"+" if k == 2 else ""}: {len(v)} escapes, new peak afterwards in {np.mean(v):.2f}')
    for k in sorted(by_count):
        v = by_count[k]; print(f'   image count {k} at the probe: {len(v)} escapes, new peak afterwards in {np.mean(v):.2f}')
    if gaps:
        print(f'   steps from escape to the next new peak: median {np.median(gaps):.0f}, q25 {np.percentile(gaps, 25):.0f}, q75 {np.percentile(gaps, 75):.0f}')
    print(f'   escapes where the true stack was larger than the image count (missed placement): {missed}/{n_esc}')
