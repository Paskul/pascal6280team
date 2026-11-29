"""Carries (lift -> next event of the same object) that end in a drop vs a placement: what did the fingers do?

Per carry: closing-direction finger command (projection of the 22 finger dims onto the mean pre-lift direction),
averaged over the 6 blocks before the outcome event and compared with the first 6 blocks of the carry; hand-object
normal force over time; box height at the outcome; carry length. Analysis only (privileged logs)."""
import json, os, sys, collections
import numpy as np


def load(f):
    out = []
    for l in open(f):
        r = json.loads(l)
        if 'scene' not in r or not r.get('privfile') or not os.path.exists(r['privfile']):
            continue
        out.append((r, np.load(r['privfile'])))
    return out


runs = {f: load(f) for f in sys.argv[1:]}
U = []
for rs in runs.values():
    for r, pv in rs:
        a = pv['actions']
        for e in r['events']:
            if e['event'] == 'lift':
                b = e['step'] // 5
                U.append(a[max(b - 6, 0):b, :, 3:].mean((0, 1)))
u = np.mean(U, 0); u /= np.linalg.norm(u)

C = collections.defaultdict(list)
for f, rs in runs.items():
    for r, pv in rs:
        a, pose, force = pv['actions'], pv['object_pose'], pv['object_hand_normal_force']
        hc = pv['object_hand_contacts']
        s = (a[:, :, 3:] @ u).mean(1)                    # per-block closing command
        ev = r['events']
        for k, e in enumerate(ev):
            if e['event'] != 'lift':
                continue
            o = e['object']
            nxt = [x for x in ev[k + 1:] if x['object'] == o and x['event'] in ('drop', 'placement', 'grasp_attempt', 'lift')]
            if not nxt or nxt[0]['event'] not in ('drop', 'placement'):
                continue
            t0, t1 = e['step'], nxt[0]['step']
            b0, b1 = t0 // 5, t1 // 5
            if b1 - b0 < 4:
                continue
            early = s[b0:b0 + 6].mean()
            late = s[max(b0, b1 - 6):b1].mean()
            last2 = s[max(b0, b1 - 2):b1].mean()
            fsum = force[:, o].sum(-1) if force.ndim == 3 else force[:, o]
            f_early = fsum[t0:t0 + 30].mean()
            f_late = fsum[max(t0, t1 - 30):t1].mean()
            nc_late = (hc[max(t0, t1 - 30):t1, o] > 0).mean()
            z1 = pose[t1, o, 2] - pose[0, o, 2]
            C[nxt[0]['event']].append(dict(early=early, late=late, last2=last2, f_early=f_early, f_late=f_late,
                                           nc_late=nc_late, z=z1, dur=t1 - t0, min_s=s[b0:b1].min()))

for lab, v in C.items():
    print(f'{lab:9s} n={len(v):3d}', '  '.join(f'{k}={np.median([x[k] for x in v]):+.3f}' for k in v[0]))
for lab, v in C.items():
    late = np.array([x['last2'] for x in v]); early = np.array([x['early'] for x in v])
    print(f'{lab:9s} frac carries whose last-2-block closing cmd < 0 (opening): {np.mean(late < 0):.2f}; '
          f'< early-carry level - 0.5 sd: {np.mean(late < early - 0.5 * np.std(early)):.2f}; min over carry < 0: '
          f'{np.mean([x["min_s"] < 0 for x in v]):.2f}')
