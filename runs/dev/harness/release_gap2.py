"""Releases onto an existing tower: height of the held box's bottom above the tower top at the release block, and the
box's speed (analysis only)."""
import json, os, sys
import numpy as np
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'
rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        pv = np.load(pf)
        pose, bounds, vel, hc = pv['object_pose'], pv['object_bounds'], pv['object_velocity'], pv['object_hand_contacts']
        gx, gy = r['goal_xy']
        for e in r['events']:
            if e['event'] not in ('placement', 'drop'):
                continue
            o, s1 = e['object'], e['step']
            if np.hypot(pose[s1, o, 0] - gx, pose[s1, o, 1] - gy) > .08:
                continue
            # last step with hand contact before s1
            s = s1
            while s > 0 and hc[s, o] == 0:
                s -= 1
            others = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[s, j, 0] - gx, pose[s, j, 1] - gy) < .06]
            if not others:
                continue
            top = max(others, key=lambda j: bounds[s, j, 1, 2])
            gap = (bounds[s, o, 0, 2] - bounds[s, top, 1, 2]) * 100
            off = np.linalg.norm(pose[s, o, :2] - pose[s, top, :2]) * 100
            sp = np.linalg.norm(vel[s, o, :3]) * 100
            tall = r["objects"][o]["size"][2] > .07; ttop = r["objects"][top]["size"][2] > .07; w = np.array(pose[s, o, 3:]); tilt = np.degrees(2*np.arcsin(min(1, np.hypot(w[1], w[2])))); rows.append((e["event"] == "placement", gap, off, sp, s1 - s, tall, ttop, tilt, len(others)))
R = np.array(rows, float); ok = R[:, 0] == 1
print(f'{len(R)} releases onto a tower, placement rate {ok.mean():.2f}')
for j, nm in ((1, 'gap cm'), (2, 'offset cm'), (3, 'box speed cm/s'), (4, 'steps contact->event')):
    x = R[:, j]; q = np.quantile(x, [.25, .5, .75]); b = np.digitize(x, q)
    print(f'{nm:20s} ok med {np.median(x[ok]):6.2f} fail med {np.median(x[~ok]):6.2f} | placement by quartile ' + ' '.join(f'{ok[b == k].mean():.2f}' for k in range(4)), np.round(q, 2))
for tall in (0, 1):
    for ttop in (0, 1):
        s = (R[:, 5] == tall) & (R[:, 6] == ttop)
        if s.sum() < 5:
            continue
        o = ok[s]
        print(f'held {"tall" if tall else "short"} on {"tall" if ttop else "short"} top: n={int(s.sum())} placement {o.mean():.2f}; '
              f'gap ok/fail {np.median(R[s][o, 1]):.1f}/{np.median(R[s][~o, 1]) if (~o).any() else float("nan"):.1f} cm; '
              f'offset ok/fail {np.median(R[s][o, 2]):.1f}/{np.median(R[s][~o, 2]) if (~o).any() else float("nan"):.1f} cm; '
              f'tilt ok/fail {np.median(R[s][o, 7]):.1f}/{np.median(R[s][~o, 7]) if (~o).any() else float("nan"):.1f} deg')
s = R[:, 5] == 1
for nm, j, edges in (('gap cm', 1, (-1, 1, 2, 3, 5, 99)), ('offset cm', 2, (0, 1, 2, 3, 99)), ('tilt deg', 7, (0, 5, 10, 20, 99))):
    x = R[s, j]; o = ok[s]
    print(f'tall held, {nm}: ' + ' '.join(f'[{a},{b}) n={int(((x >= a) & (x < b)).sum())} {o[(x >= a) & (x < b)].mean() if ((x >= a) & (x < b)).any() else float("nan"):.2f}' for a, b in zip(edges[:-1], edges[1:])))
