#!/usr/bin/env python
"""Offline (open-loop) replay of windowed nearest-subgoal localization on logged baseline traces.

Uses only the logged distances d_j(t) = ||z_t - g_j||^2. For each call, the localizer picks
argmin_j d_j over j in [p - back, p + fwd] and keeps p monotone. Compares the localized index with
the threshold index and with the clock (call/16) around the simulator's placement events.
"""
import json
import sys
from pathlib import Path

import numpy as np


def localize(d, back=1, fwd=3, confirm=1):
    p, run, cand, out = 0, 0, None, []
    for row in d:
        lo, hi = max(0, p-back), min(len(row)-1, p+fwd)
        j = lo+int(np.argmin(row[lo:hi+1]))
        if j > p:
            run = run+1 if j == cand else 1
            cand = j
            if run >= confirm:
                p, run, cand = j, 0, None
        else:
            run, cand = 0, None
        out.append(p)
    return np.array(out)


def main():
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if '"scene"' in l]
    back, fwd, confirm = (int(x) for x in (sys.argv[2:5] if len(sys.argv) > 4 else (1, 3, 1)))
    for r in sorted(rows, key=lambda r: r['scene']):
        recs = r['trace'][1:]
        d = np.array([x['d'] for x in recs])
        m = np.array([x['m'] for x in recs])
        p = localize(d, back, fwd, confirm)
        placed = np.array(r['timeline']['placed'])
        cols = range(0, len(d), 24)
        print(f"scene {r['scene']} placed {r['placed']} stages {r['stage_steps']} ref {r['ref_steps']}")
        print('   call  ' + ' '.join(f'{c:4d}' for c in cols))
        print('   clock ' + ' '.join(f'{c//16:4d}' for c in cols))
        print('   thr m ' + ' '.join(f'{m[c]:4d}' for c in cols))
        print('   loc p ' + ' '.join(f'{p[c]:4d}' for c in cols))
        print('   placed' + ' '.join(f'{placed[c]:4d}' for c in cols))


if __name__ == '__main__':
    main()
