#!/usr/bin/env python
"""Offline replay of a release gate (analysis only): at the policy's finger-opening onset over the tower, estimate
the held box's offset from the tower top by dead reckoning (as the cell would), and if it exceeds T, re-centre.
Dead reckoning: hand centroid c0 at call 0 (= true hand point - (5.16, 3.22) cm), T = 1.5 cm x executed wrist
commands, held box = c0 + T + kbox; tower top = goal (first box) or c0 + T at the last placed box's release + kplace.
Counterfactual: the re-centred offset = true offset vector - estimated vector; success from the measured
P(growth | offset at onset) curve. Usage: gate_replay.py RUN.jsonl ..."""
import sys
from pathlib import Path
import numpy as np
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from taxonomy import load
from release_diag import members_at

U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
              0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277], np.float32)
KBOX, KPLACE = np.array([0.0386, -0.0078]), np.array([0.0376, -0.0098])
C0OFF = np.array([0.0516, 0.0322])
BINS = ((0, .01, .95), (.01, .015, .95), (.015, .02, .86), (.02, .03, .76), (.03, .05, .07), (.05, 9, .10))


def p_ok(d):
    for lo, hi, p in BINS:
        if lo <= d < hi:
            return p


rows = []
n_ep = 0
for path in sys.argv[1:]:
    for r in load(path):
        n_ep += 1
        pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
        pose, bounds, hand, acts = pv['object_pose'], pv['object_bounds'], pv['hand'], pv['actions']
        fcmd = (acts[:, :, 3:] @ U).mean(1)
        Tcum = np.concatenate([[np.zeros(2)], np.cumsum(acts[:, :, :2].sum(1), 0) * 0.015])   # T before call k
        c0 = hand[0, :2] - C0OFF
        gx, gy = r['goal_xy']
        last_rel_T = None
        for e in r['events']:
            if e['event'] not in ('drop', 'placement'):
                continue
            t, o = e['step'], e['object']
            kr = t // 5
            t0 = max(0, t - 1)
            mem = members_at(pv, t0, gx, gy, r['half'])
            mem[o] = False
            has_tower = bool(mem.any())
            if has_tower:
                js = list(np.flatnonzero(mem))
                j = max(js, key=lambda i: bounds[t0, i, 1, 2])
                ks = [kk for kk in range(max(0, kr - 20), min(len(fcmd), kr + 1)) if fcmd[kk] < -0.15]
                cnt = r['timeline']['count']
                grew = int(cnt[min(len(cnt) - 1, (t + 40) // 5)] > cnt[max(0, kr - 1)])
                if ks and last_rel_T is not None:
                    k = ks[0]
                    s = min(t0, 5 * k)
                    gap = bounds[s, o, 0, 2] - bounds[s, j, 1, 2]
                    true_vec = pose[s, o, :2] - pose[s, j, :2]
                    box_est = c0 + Tcum[k] + KBOX
                    top_est = c0 + last_rel_T + KPLACE
                    est_vec = box_est - top_est
                    rows.append(dict(grew=grew, gap=gap, true=true_vec, est=est_vec,
                                     box_err=float(np.linalg.norm(box_est - pose[s, o, :2])),
                                     top_err=float(np.linalg.norm(top_est - pose[s, j, :2])),
                                     tall=r['objects'][o]['size'][2] > .07))
            if e['event'] == 'placement':
                last_rel_T = Tcum[kr]
        # first box: tower top = goal; not replayed (releases onto the empty zone almost never fail)
rows = [x for x in rows if x['gap'] < 0.01]
print(f'{n_ep} episodes; {len(rows)} commanded releases resting on a tower with a remembered top')
tn = np.array([np.linalg.norm(x['true']) for x in rows]); en = np.array([np.linalg.norm(x['est']) for x in rows])
err = np.array([np.linalg.norm(x['true'] - x['est']) for x in rows])
print('true offset q25/50/75/90 (cm):', np.percentile(tn * 100, [25, 50, 75, 90]).round(1))
print('|est - true| q25/50/75/90 (cm):', np.percentile(err * 100, [25, 50, 75, 90]).round(1))
print('  held-box DR error:', np.percentile([100 * x['box_err'] for x in rows], [50, 90]).round(1),
      '; tower-top DR error:', np.percentile([100 * x['top_err'] for x in rows], [50, 90]).round(1))
base = sum(x['grew'] for x in rows)
for T in (0.015, 0.02, 0.025, 0.03):
    fire = en > T
    exp = 0.0
    for x, f in zip(rows, fire):
        if f:
            exp += p_ok(float(np.linalg.norm(x['true'] - x['est'])))
        else:
            exp += x['grew']
    tp = sum(1 for x, f in zip(rows, fire) if f and np.linalg.norm(x['true']) > .03)
    fp = sum(1 for x, f in zip(rows, fire) if f and np.linalg.norm(x['true']) < .015)
    print(f'T={100*T:.1f} cm: fires {fire.sum()} ({fire.sum()/n_ep:.2f}/ep), on true >3 cm {tp} of {(tn > .03).sum()}, on true <1.5 cm {fp}; '
          f'growth {base} -> {exp:.0f} expected (+{(exp-base)/n_ep:.3f} placements/ep)')
# perfect-estimate ceiling
ceil = sum(p_ok(0.005) if np.linalg.norm(x['true']) > .02 else x['grew'] for x in rows)
print(f'ceiling (perfect centring of every >2 cm): +{(ceil-base)/n_ep:.3f} placements/ep')
