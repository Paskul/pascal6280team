#!/usr/bin/env python
"""Mechanism check of the round-6 squeeze switch from the agent trace + privileged logs (analysis only).

usage: sq_check.py ARM.jsonl [CTRL.jsonl]
For every 'sq on' trace event: steps since the last lift (or 'no carry' if no lift of a box is in progress),
grip force (hand-box normal force of the carried box) in the 10 steps before vs 10-20 steps after; how the squeeze
ended (release / lost) and what the carry ended in. With a control file: drop rate per carry and per box height
class, arm vs control."""
import json
import os
import sys
from collections import Counter

import numpy as np


def carries(r):
    """(lift step, end step, object, outcome) for lifts that end in a drop or a placement."""
    ev, out = r['events'], []
    for k, e in enumerate(ev):
        if e['event'] != 'lift':
            continue
        o = e['object']
        nxt = [x for x in ev[k + 1:] if x['object'] == o and x['event'] in ('drop', 'placement', 'grasp_attempt', 'lift')]
        if nxt and nxt[0]['event'] in ('drop', 'placement'):
            out.append((e['step'], nxt[0]['step'], o, nxt[0]['event']))
    return out


def load(path):
    return [json.loads(l) for l in open(path) if '"scene"' in l]


def drop_stats(rows, label):
    c = [(r['objects'][o]['size'][2] > .07, out == 'drop') for r in rows for (_, _, o, out) in carries(r)]
    if not c:
        return
    c = np.array(c)
    print(f'{label:10s} carries {len(c):4d}  drop rate {c[:, 1].mean():.3f}  tall {c[c[:, 0], 1].mean():.3f} (n={c[:, 0].sum()})  '
          f'short {c[~c[:, 0], 1].mean():.3f} (n={(~c[:, 0]).sum()})  per episode: lifts {len(c) / len(rows):.2f}')


def main():
    rows = load(sys.argv[1])
    kinds, lag, fb, fa, ends = Counter(), [], [], [], Counter()
    for r in rows:
        tr = r.get('trace') or []
        sq = [t for t in tr if 'sq' in t]
        kinds.update(t['sq'] for t in sq)
        if not r.get('privfile') or not os.path.exists(r['privfile']):
            continue
        F = np.load(r['privfile'])['object_hand_normal_force'].sum(-1)      # (T, objects)
        C = carries(r)
        for i, t in enumerate(sq):
            if t['sq'] != 'on':
                continue
            s = t['k'] * 5
            live = [c for c in C if c[0] <= s + 5 < c[1]]
            if not live:
                ends['on outside a labelled carry'] += 1
                continue
            l0, l1, o, out = live[0]
            lag.append(s - l0)
            if s + 20 < len(F):
                fb.append(F[max(s - 10, 0):s, o].mean()); fa.append(F[s + 10:s + 20, o].mean())
            nxt = next((u['sq'] for u in sq[i + 1:] if u['sq'] != 'on'), 'none')
            ends[f'{out} / squeeze ended by {nxt}'] += 1
    print('trace sq events:', dict(kinds))
    if lag:
        print(f'squeeze start after the lift: median {np.median(lag):.0f} steps (10-90%: {np.percentile(lag, 10):.0f}-{np.percentile(lag, 90):.0f}); '
              f'grip force before {np.median(fb):.1f} N -> after {np.median(fa):.1f} N (median of per-carry change {np.median(np.subtract(fa, fb)):+.1f} N)')
    for k, v in sorted(ends.items()):
        print(f'  {k}: {v}')
    drop_stats(rows, 'arm')
    if len(sys.argv) > 2:
        ctrl = load(sys.argv[2])
        keys = {(r['scene'], r['sample_seed']) for r in rows}
        drop_stats([r for r in ctrl if (r['scene'], r['sample_seed']) in keys], 'control')


if __name__ == '__main__':
    main()
