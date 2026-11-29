#!/usr/bin/env python
"""What happens after a mechanism first fires (PDF T0-style, from closed-loop data).

Arm and control share random numbers, so they are identical until the first firing at step t. For each
fired episode: placed at t, new peaks after t, and whether the next box came within 600 steps, in the
arm vs in the control's continuation of the same episode.  usage: after_trigger.py CONTROL.jsonl ARM.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np


def load(p):
    return {(r['scene'], r['sample_seed']): r for r in map(json.loads, Path(p).read_text().splitlines()) if 'scene' in r}


ctrl, arm = load(sys.argv[1]), load(sys.argv[2])
KEYS = ('esc', 'guard', 'boost', 'sync')
rows, kinds = [], {}
for key, a in arm.items():
    if key not in ctrl:
        continue
    tr = [t for t in a.get('trace', []) or [] if any(k in t for k in KEYS)]
    for t in tr:
        k = next(k for k in KEYS if k in t)
        lab = f"{k}:{t[k]}" if k == 'esc' else k
        kinds[lab] = kinds.get(lab, 0) + 1
    if not tr:
        continue
    t0 = 5 * tr[0]['k']
    c = ctrl[key]
    def after(r):
        st = r['stage_steps']
        base = sum(s <= t0 for s in st)
        nxt = [s for s in st if s > t0]
        return base, len(nxt), (nxt[0] - t0) if nxt else None
    (ba, na, ta), (bc, nc, tc) = after(a), after(c)
    rows.append(dict(scene=key[0], t=t0, base_a=ba, base_c=bc, new_a=na, new_c=nc, ta=ta, tc=tc))
print(f'{Path(sys.argv[2]).stem}: events {kinds}')
if not rows:
    sys.exit('no fired episodes')
r = rows
same = np.mean([x['base_a'] == x['base_c'] for x in r])
na, nc = np.array([x['new_a'] for x in r]), np.array([x['new_c'] for x in r])
w = lambda v, h: np.mean([x[v] is not None and x[v] <= h for x in r])
print(f'{len(r)} fired episodes; first firing at step median {np.median([x["t"] for x in r]):.0f}; '
      f'same peak at firing in arm and control: {same:.2f}')
print(f'boxes added after the first firing: arm {na.mean():.2f} vs control {nc.mean():.2f} '
      f'(paired d {np.mean(na - nc):+.2f} ± {np.std(na - nc, ddof=1) / np.sqrt(len(r)):.2f})')
print(f'next box within 600 steps of the firing: arm {w("ta", 600):.2f} vs control {w("tc", 600):.2f}; '
      f'ever: arm {np.mean(na > 0):.2f} vs control {np.mean(nc > 0):.2f}')
