#!/usr/bin/env python
"""Analyze planner traces written by agent_v0 (trace=True) through nbeval.py.

For every episode: the threshold-rule index vs time, the nearest-subgoal index (argmin_j d_j) vs
time, how close the agent ever got to each subgoal relative to tau*gap, and where the index froze.
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if '"scene"' in l]


def main():
    rows = load(sys.argv[1])
    tau = 0.25
    stall_ratio = []
    for r in sorted(rows, key=lambda r: r['scene']):
        tr = r.get('trace')
        if not tr:
            continue
        gap = np.array(tr[0]['gap'])
        recs = tr[1:]
        d = np.array([x['d'] for x in recs])          # (K, M) squared distances to every subgoal
        m = np.array([x['m'] for x in recs])          # active index per call
        K, M = d.shape
        near = d.argmin(1)
        # ratio of best-ever distance to the threshold for the subgoal the episode froze on
        frozen = m[-1]
        first = int(np.argmax(m == frozen))
        best = d[first:, frozen].min()
        stall_ratio.append(best/(tau*gap[frozen]))
        placed = np.array(r['timeline']['placed'])
        ref_block = np.arange(K)//16                  # reference subgoal index by clock (every 16 blocks)
        print(f"scene {r['scene']} placed {r['placed']} stages {r['stage_steps']} ref {r['ref_steps']} "
              f"final idx {m[-1]}/{M-1} frozen since call {first} (step {first*5}); "
              f"best d/tau*gap there {best/(tau*gap[frozen]):.2f}")
        # compact timeline every 32 calls: call, ref idx by clock, threshold idx, nearest idx, placed
        cols = range(0, K, 24)
        print('   call  ' + ' '.join(f'{c:4d}' for c in cols))
        print('   clock ' + ' '.join(f'{ref_block[c]:4d}' for c in cols))
        print('   thr m ' + ' '.join(f'{m[c]:4d}' for c in cols))
        print('   near  ' + ' '.join(f'{near[c]:4d}' for c in cols))
        print('   placed' + ' '.join(f'{placed[c]:4d}' for c in cols))
        print('   gap   ' + ' '.join(f'{g:5.1f}' for g in gap))
        print('   min d ' + ' '.join(f'{x:5.1f}' for x in d.min(0)))
        print('   thr   ' + ' '.join(f'{tau*g:5.1f}' for g in gap))
    if stall_ratio:
        s = np.array(stall_ratio)
        print(f'\nfrozen-subgoal best d / (tau*gap): median {np.median(s):.2f}, >1 in {np.mean(s > 1):.0%} of episodes')


if __name__ == '__main__':
    main()
