#!/usr/bin/env python
"""Classify real grasp attempts (release artifacts removed) from privileged logs. Analysis only.

usage: fail_kinds.py RESULTS.jsonl [...]
For each attempt: was the box at its start position (untouched) or moved before (e.g. dropped), is it
tipped (> 30 deg from upright), did the hand rise > 3 cm during the attempt (lift motion), and the
outcome. Also what follows a failure: hand height +50 steps, steps to the next real attempt.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempts import attempts  # noqa: E402

DEV = Path(__file__).resolve().parents[1]


def tilt_deg(q):
    w, x, y, z = q
    # body z-axis in world: third column of the rotation matrix
    zz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(abs(zz), -1, 1))))   # boxes are symmetric: up or down


def main():
    rows = []
    for path in sys.argv[1:]:
        for r in map(json.loads, open(path)):
            if 'events' not in r:
                continue
            pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV/r['privfile'])
            pose = pv['object_pose']
            hand = pv['hand']
            A = [a for a in attempts(r) if not a['artifact']]
            for n, a in enumerate(A):
                o, t0, t1 = a['obj'], a['step'], a['end']
                moved = float(np.linalg.norm(pose[t0, o, :2] - pose[0, o, :2]))
                k0, k1 = t0 // 5, min(len(hand) - 1, t1 // 5 + 1)
                hz = hand[k0:k1 + 1, 2]
                rise = float(hand[k1, 2] - hz.min()) if len(hz) else 0.
                nxt = [b['step'] - t1 for b in A[n + 1:]]
                rows.append(dict(scene=r['scene'], ok=a['ok'], moved=moved > .02, tipped=tilt_deg(pose[t0, o, 3:]) > 30,
                                 rise=rise, dur=t1 - t0, after50=float(hand[min(len(hand) - 1, k1 + 10), 2] - hand[k1, 2]),
                                 next=nxt[0] if nxt else None, late=t1 > 1795 - 150, file=Path(path).stem))
    R = rows
    ok = np.array([x['ok'] for x in R])
    print(f'{len(R)} real attempts, success {ok.mean():.2f}')
    groups = defaultdict(list)
    for x in R:
        key = ('moved/dropped box' if x['moved'] else 'box at start position') + (', tipped' if x['tipped'] else ', upright')
        groups[key].append(x['ok'])
    for k, v in sorted(groups.items()):
        print(f'  {k:38s}: n={len(v):3d} success {np.mean(v):.2f}')
    F = [x for x in R if not x['ok']]
    lift_like = np.array([x['rise'] > .03 for x in F])
    print(f'{len(F)} real failures: hand rose >3 cm during the attempt (empty lift) {lift_like.mean():.2f}; '
          f'median attempt length {np.median([x["dur"] for x in F]):.0f} steps')
    print(f'  on a moved/dropped box: {np.mean([x["moved"] for x in F]):.2f}; tipped: {np.mean([x["tipped"] for x in F]):.2f}; '
          f'in the last 150 steps: {np.mean([x["late"] for x in F]):.2f}')
    nx = [x['next'] for x in F if x['next'] is not None]
    print(f'  next real attempt after a failure: median {np.median(nx):.0f} steps (n={len(nx)}; none: {len(F) - len(nx)}); '
          f'hand height change in the 50 steps after: median {100 * np.median([x["after50"] for x in F]):+.1f} cm')
    for lab, sub in (('empty-lift failures', [x for x in F if x['rise'] > .03]),
                     ('no-lift failures', [x for x in F if x['rise'] <= .03])):
        nx = [x['next'] for x in sub if x['next'] is not None]
        print(f'  {lab:20s} n={len(sub):3d}: next attempt median {np.median(nx) if nx else float("nan"):.0f} steps '
              f'(none {len(sub) - len(nx)}), hand +50 steps {100 * np.median([x["after50"] for x in sub]):+.1f} cm')


if __name__ == '__main__':
    main()
