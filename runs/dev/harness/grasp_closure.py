#!/usr/bin/env python
"""Commanded finger closure (rebuilt from the logged actions, see drop_closure.py) at the end of real grasp attempts:
successes vs failures, per box height class; plus the grip force and fingers in contact at the attempt's end.
Analysis only (privileged logs).  usage: grasp_closure.py hand_limits.npz RESULTS.jsonl [...]"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempts import attempts  # noqa: E402

U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
              0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277])
L = np.load(sys.argv[1])
low, high, t0, scale = L['low'], L['high'], L['t0'], L['scale']
rows = []
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if 'scene' not in r or not r.get('privfile') or not os.path.exists(r['privfile']):
            continue
        pv = np.load(r['privfile'])
        a = np.clip(pv['actions'].reshape(-1, 25), -1, 1)
        T = np.empty((len(a) + 1, 25)); T[0] = t0
        for k in range(len(a)):
            T[k + 1] = np.clip(T[k] + a[k] * scale, low, high)
        F, hc = pv['object_hand_normal_force'], pv['object_hand_contacts']
        hand = pv['hand']                                          # (blocks, 3) hand point per block
        for at in attempts(r):
            if at['artifact']:
                continue
            o, s0, s1 = at['obj'], at['step'], at['end']
            if s1 >= len(T) - 1:
                continue
            # closure gained during the attempt, and total closure relative to the open start posture
            gain = float((T[s1, 3:] - T[s0, 3:]) @ U)
            tot = float((T[s1, 3:] - t0[3:]) @ U)
            nf = float((F[max(s1 - 5, 0):s1 + 1, o] > .2).sum(-1).mean())
            rows.append(dict(ok=at['ok'], tall=r['objects'][o]['size'][2] > .07, gain=gain, tot=tot, nf=nf,
                             F=float(F[max(s1 - 5, 0):s1 + 1, o].sum(-1).mean()), dur=s1 - s0))
for tl in (0, 1):
    v = [x for x in rows if x['tall'] == tl]
    ok = np.array([x['ok'] for x in v], bool)
    def med(k, m):
        return np.median([x[k] for x, mm in zip(v, m) if mm]) if m.any() else np.nan
    tot = np.array([x['tot'] for x in v]); q = np.median(tot)
    print(f'tall={tl} attempts {len(v)} success {ok.mean():.2f} | closure gained in attempt: ok {med("gain", ok):.2f} fail {med("gain", ~ok):.2f} '
          f'| total closure at end: ok {med("tot", ok):.2f} fail {med("tot", ~ok):.2f} | success low-closure half {ok[tot < q].mean():.2f} '
          f'high half {ok[tot >= q].mean():.2f} | force at end ok {med("F", ok):.0f} fail {med("F", ~ok):.0f} N | fingers in contact ok '
          f'{med("nf", ok):.1f} fail {med("nf", ~ok):.1f} | duration ok {med("dur", ok):.0f} fail {med("dur", ~ok):.0f}')
