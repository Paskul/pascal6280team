"""Tilt of carried boxes over the carry (analysis only): angle of the box's z axis from vertical at the lift + k
blocks, by carry outcome (placement / slip far from the goal / drop at the tower), tall vs short.
Usage: tilt_carry.py RUN.jsonl ..."""
import json, os, sys
import numpy as np
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'


def tilt(q):
    w, x, y, z = q
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))   # box z axis vs world z


K = (0, 2, 4, 8, 16)
rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        pv = np.load(pf)
        pose = pv['object_pose']
        T = pose.shape[0]
        gx, gy = r['goal_xy']
        ev = r['events']
        for i, e in enumerate(ev):
            if e['event'] != 'lift':
                continue
            o, s = e['object'], e['step']
            end = next((f for f in ev[i + 1:] if f['object'] == o and f['event'] in ('placement', 'drop')), None)
            if end is None:
                continue
            xy = pose[end['step'], o, :2]
            far = np.hypot(xy[0] - gx, xy[1] - gy) > .08
            out = 'place' if end['event'] == 'placement' else ('slip' if far else 'drop@tower')
            tl = [tilt(pose[min(T - 1, s + 5 * k), o, 3:]) if s + 5 * k < end['step'] else np.nan for k in K]
            # tilt 1 block before the end event (the release / slip moment)
            tl.append(tilt(pose[max(s, end['step'] - 5), o, 3:]))
            rows.append((r['objects'][o]['size'][2] > .07, out, tl))

for tall in (True, False):
    sel = [x for x in rows if x[0] == tall]
    print(f'{"tall" if tall else "short"} carries: {len(sel)}')
    for out in ('place', 'slip', 'drop@tower'):
        t = np.array([x[2] for x in sel if x[1] == out])
        if not len(t):
            continue
        cells = ' '.join(f'+{k}b {np.nanmedian(t[:, j]):5.1f}/{np.nanmean(t[:, j] >= 5) if np.isfinite(t[:, j]).any() else float("nan"):.2f}' for j, k in enumerate(K))
        print(f'  {out:10s} n={len(t):3d} median tilt deg / share >= 5:  {cells}  | at end {np.median(t[:, -1]):5.1f}/{np.mean(t[:, -1] >= 5):.2f}')
    # outcome by tilt 2 blocks after the lift
    t2 = np.array([x[2][1] for x in sel]); outs = np.array([x[1] for x in sel])
    ok = np.isfinite(t2)
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 180)):
        s = ok & (t2 >= lo) & (t2 < hi)
        if s.any():
            print(f'    tilt at +2 blocks [{lo},{hi}) n={int(s.sum()):3d}: place {np.mean(outs[s] == "place"):.2f} slip {np.mean(outs[s] == "slip"):.2f} drop@tower {np.mean(outs[s] == "drop@tower"):.2f}')
