#!/usr/bin/env python
"""The release moment onto a tower (analysis only, privileged logs + the executed actions).
Per release onto an existing tower: when the box first rests on the tower top (bottom within 0.4 cm of the top
box's top face, overlapping it), how long it rests in hand before the hand lets go, how far it drifts meanwhile,
the box offset when the policy's fingers start to open (first executed block whose finger command along the
closing direction < -0.15), and the wrist xy motion while resting.
Usage: release_onset.py RUN.jsonl ..."""
import sys
from pathlib import Path
import numpy as np
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from taxonomy import load
from release_diag import members_at, tilt_deg

U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
              0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277], np.float32)


def q(a, p=(25, 50, 75), s=1.0):
    a = np.asarray([x for x in a if x is not None], float)
    return (' / '.join(f'{np.percentile(a, x) * s:.1f}' for x in p) + f' (n={len(a)})') if len(a) else '-'


rows = []
for path in sys.argv[1:]:
    for r in load(path):
        pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
        pose, bounds = pv['object_pose'], pv['object_bounds']
        hc = pv['object_hand_contacts']
        acts = pv['actions']                       # (calls, 5, 25)
        fcmd = (acts[:, :, 3:] @ U).mean(1)        # per call
        wxy = acts[:, :, :2].sum(1)                # per call, wrist xy command (units)
        gx, gy = r['goal_xy']
        for e in r['events']:
            if e['event'] not in ('drop', 'placement'):
                continue
            t, o = e['step'], e['object']
            t0 = max(0, t - 1)
            mem = members_at(pv, t0, gx, gy, r['half'])
            mem[o] = False
            if not mem.any():
                continue
            js = list(np.flatnonzero(mem))
            j = max(js, key=lambda i: bounds[t0, i, 1, 2])
            k = (t + 40) // 5
            cnt = r['timeline']['count']
            grew = int(cnt[min(len(cnt) - 1, k)] > cnt[max(0, t // 5 - 1)])
            gap = bounds[:, o, 0, 2] - bounds[:, j, 1, 2]
            off = np.linalg.norm(pose[:, o, :2] - pose[:, j, :2], axis=1)
            edge = r['objects'][j]['size'][0]
            rest = (gap < 0.004) & (off < edge)
            # first step of the resting run that ends at the release
            s = t0
            while s > 0 and rest[s - 1] and t0 - s < 400:
                s -= 1
            resting = bool(rest[t0])
            # policy finger opening onset: first call in the last 20 before the release with fcmd < -0.15
            kr = t // 5
            ks = [kk for kk in range(max(0, kr - 20), min(len(fcmd), kr + 1)) if fcmd[kk] < -0.15]
            k_open = ks[0] if ks else None
            row = dict(grew=grew, tall=r['objects'][o]['size'][2] > .07, resting=resting,
                       rest_blocks=(t0 - s) / 5 if resting else None,
                       off_rel=off[t0], off_contact=off[s] if resting else None,
                       drift=(off[t0] - off[s]) if resting else None,
                       open_before=(kr - k_open) if k_open is not None else None,
                       off_open=off[min(t0, 5 * k_open)] if k_open is not None else None,
                       gap_open=gap[min(t0, 5 * k_open)] if k_open is not None else None,
                       wmove=float(np.abs(wxy[max(0, s // 5):kr + 1]).sum() * 1.5) if resting else None,
                       tilt_rel=tilt_deg(pose[t0, o, 3:]),
                       tilt_contact=tilt_deg(pose[s, o, 3:]) if resting else None)
            rows.append(row)
for name, sel in (('grew', lambda x: x['grew']), ('failed', lambda x: not x['grew'])):
    g = [x for x in rows if sel(x)]
    gr = [x for x in g if x['resting']]
    print(f'== {name}: {len(g)} releases, resting on the top at the release {len(gr)}')
    print('   blocks resting in hand before let-go', q([x['rest_blocks'] for x in gr]))
    print('   offset at first contact (cm)', q([x['off_contact'] for x in gr], s=100), '| at release', q([x['off_rel'] for x in gr], s=100))
    print('   drift while resting (cm)', q([x['drift'] for x in gr], s=100))
    print('   wrist xy commanded while resting (cm)', q([x['wmove'] for x in gr], s=100))
    print('   tilt at contact (deg)', q([x['tilt_contact'] for x in gr]), '| at release', q([x['tilt_rel'] for x in gr]))
    print('   policy opening onset: blocks before let-go', q([x['open_before'] for x in g]), '; none in last 20:', sum(x['open_before'] is None for x in g))
    print('   offset at opening onset (cm)', q([x['off_open'] for x in g], s=100), '; gap at onset (cm)', q([x['gap_open'] for x in g], s=100))
    print('   tall share', round(float(np.mean([x['tall'] for x in g])), 2))
# release success by offset at opening onset (resting releases)
g = [x for x in rows if x['off_open'] is not None and x['gap_open'] is not None and x['gap_open'] < 0.01]
for lo, hi in ((0, .01), (.01, .015), (.015, .02), (.02, .03), (.03, .05), (.05, 1)):
    s = [x['grew'] for x in g if lo <= x['off_open'] < hi]
    print(f'offset at onset {100*lo:.1f}-{100*hi:.1f} cm: growth {np.mean(s) if s else float("nan"):.2f} (n={len(s)})')
