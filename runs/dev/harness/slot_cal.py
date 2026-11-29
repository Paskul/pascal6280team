#!/usr/bin/env python
"""Calibrate the box-position bias of final_H's init-frame triangulation per (start slot, height class), on the init
frames of all val scenes against the scene configs' true box positions (analysis/calibration only).
Also: does the triangulated z separate short (5.5 cm) from tall (8.5 cm) boxes?
Usage: slot_cal.py [FIRST LAST]"""
import sys
from collections import defaultdict
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO)
from cube_pick.varied_boxes import varied_box_scene
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/final_H.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
a = A.__new__(A)
first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(g['seeds']))
B = defaultdict(list); Z = defaultdict(list); miss = 0; n = 0
for i in range(first, last):
    seed = int(g['seeds'][i])
    cfg = varied_box_scene(seed)
    boxes = a._init_boxes(a._bdesc(np.asarray(g['init_frames'][i])))
    for ob in cfg.objects:
        n += 1
        xy = np.array(ob.xy)
        cand = [b for b in boxes if np.hypot(*(b['xyz'][:2] - xy)) < 0.04]
        if not cand:
            miss += 1
            continue
        b = min(cand, key=lambda b: np.hypot(*(b['xyz'][:2] - xy)))
        slot = ('far' if xy[0] < -0.255 else 'near') + ('-' if xy[1] < 0 else '+')
        h = 'T' if ob.size[2] > .07 else 'S'
        B[(slot, h)].append(b['xyz'][:2] - xy)
        Z[h].append(b['xyz'][2])
        Z[(slot, h)].append(b['xyz'][2])
print(f'scenes {first}..{last - 1}: {n} boxes, {miss} not found within 4 cm')
for k in sorted(B):
    v = np.array(B[k])
    print(f'{str(k):14s} n={len(v):3d} bias ({100*v[:,0].mean():+.2f}, {100*v[:,1].mean():+.2f}) cm  sd ({100*v[:,0].std():.2f}, {100*v[:,1].std():.2f})  max|.| {100*np.abs(v).max():.2f}')
for h in ('S', 'T'):
    z = np.array(Z[h])
    print(f'triangulated z of {h}: q0/q50/q100 {np.percentile(100*z, [0, 50, 100]).round(2)} cm')
for k in sorted(k for k in Z if isinstance(k, tuple)):
    z = np.array(Z[k])
    print(f'   z {k}: min {100*z.min():.2f} max {100*z.max():.2f}')
