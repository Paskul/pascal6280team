#!/usr/bin/env python
"""Where does the policy aim a box it releases onto the tower: at the actual tower top or at the zone centre?
(analysis only). For each release onto an existing tower (resting releases with a commanded opening):
box xy at the release relative to the goal centre, and the top box's offset from the goal centre.
If the policy aims at the zone centre, (box - goal) is small and (box - top) ~ -(top - goal).
Also: where the first box lands relative to the goal centre. Usage: aim_point.py RUN.jsonl ..."""
import sys
from pathlib import Path
import numpy as np
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from taxonomy import load
from release_diag import members_at

first, rows = [], []
for path in sys.argv[1:]:
    for r in load(path):
        pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
        pose, bounds = pv['object_pose'], pv['object_bounds']
        g = np.array(r['goal_xy'])
        cnt = r['timeline']['count']
        for e in r['events']:
            if e['event'] not in ('drop', 'placement'):
                continue
            t, o = e['step'], e['object']
            t0 = max(0, t - 1)
            mem = members_at(pv, t0, *g, r['half'])
            mem[o] = False
            grew = int(cnt[min(len(cnt) - 1, (t + 40) // 5)] > cnt[max(0, t // 5 - 1)])
            if not mem.any():
                if e['event'] == 'placement':
                    first.append(pose[min(len(pose) - 1, t + 40), o, :2] - g)
                continue
            js = list(np.flatnonzero(mem))
            j = max(js, key=lambda i: bounds[t0, i, 1, 2])
            base = min(js, key=lambda i: bounds[t0, i, 0, 2])
            gap = bounds[t0, o, 0, 2] - bounds[t0, j, 1, 2]
            if gap > 0.01:
                continue
            rows.append(dict(box_g=pose[t0, o, :2] - g, top_g=pose[t0, j, :2] - g, base_g=pose[t0, base, :2] - g,
                             grew=grew, n=len(js)))
first = np.array(first)
print(f'first box rest position - goal (cm): mean {100*first.mean(0).round(4)}, |.| q50/q90 {np.percentile(100*np.linalg.norm(first, axis=1), [50, 90]).round(1)}')
bg = np.array([x['box_g'] for x in rows]); tg = np.array([x['top_g'] for x in rows]); bt = bg - tg
print(f'{len(rows)} resting releases onto a tower')
print(f'  |box - goal| q50/q90 {np.percentile(100*np.linalg.norm(bg, axis=1), [50, 90]).round(1)} cm; |top - goal| q50/q90 {np.percentile(100*np.linalg.norm(tg, axis=1), [50, 90]).round(1)}; |box - top| q50/q90 {np.percentile(100*np.linalg.norm(bt, axis=1), [50, 90]).round(1)}')
# regression of (box - goal) on (top - goal): slope 1 = aims at the tower; 0 = aims at the goal centre
for ax, nm in ((0, 'x'), (1, 'y')):
    A = np.c_[tg[:, ax], np.ones(len(tg))]
    coef = np.linalg.lstsq(A, bg[:, ax], rcond=None)[0]
    print(f'  {nm}: box-goal = {coef[0]:.2f} x (top-goal) + {100*coef[1]:.2f} cm;  sd(top-goal) {100*tg[:, ax].std():.2f} cm, sd(box-goal) {100*bg[:, ax].std():.2f}, sd(box-top) {100*bt[:, ax].std():.2f}')
# does the top's offset from the goal predict failure?
tn = np.linalg.norm(tg, axis=1)
for lo, hi in ((0, .01), (.01, .02), (.02, .03), (.03, .2)):
    s = [x['grew'] for x, d in zip(rows, tn) if lo <= d < hi]
    print(f'  top box {100*lo:.0f}-{100*hi:.0f} cm from goal: growth {np.mean(s):.2f} (n={len(s)})')
