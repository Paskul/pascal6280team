#!/usr/bin/env python
"""Offline (open-loop) evaluation of subgoal-advance rules on logged baseline traces.

Ground truth per call: P(t) = boxes placed so far (simulator, analysis only). Subgoal j shows
ref_placed(j) = #(reference placements <= sub_step j) boxes. A rule outputs a target subgoal T(t).
  ahead  error: ref_placed(T) > P + 1   (target already shows a box that is not placed yet... and one more)
  behind error: ref_placed(T) < P       (target still shows fewer boxes than are placed -> stall)
Reported as % of calls, plus the mean number of calls the target spends behind after a placement.
"""
import json
import sys
from pathlib import Path

import numpy as np

SUB = 80


def ref_placed_table(ref_steps, n):
    sub_steps = np.minimum(SUB*(np.arange(n)+1), max(ref_steps))   # last subgoal = final frame
    return np.array([(np.array(ref_steps) <= s).sum() for s in sub_steps])


def rule_threshold(d, gap, tau):
    m, out = 0, []
    for row in d:
        while m < len(row)-1 and row[m] < tau*gap[m]:
            m += 1
        out.append(m)
    return np.array(out)


def rule_next_closer(d, gap, tau, K, margin=1.0):
    """Threshold rule, plus: advance when d_{m+1} < margin * d_m for K consecutive calls."""
    m, run, out = 0, 0, []
    for row in d:
        while m < len(row)-1 and row[m] < tau*gap[m]:
            m, run = m+1, 0
        if m < len(row)-1 and row[m+1] < margin*row[m]:
            run += 1
            if run >= K:
                m, run = m+1, 0
        else:
            run = 0
        out.append(m)
    return np.array(out)


def rule_pursuit(d, slack=0.5, rate=2.0, back=1, fwd=2, look=1.0):
    pos, out = 0.0, []
    for k, row in enumerate(d):
        j0 = int(pos)
        lo, hi = max(0, j0-back-1), min(len(row)-1, j0+fwd-1)
        s = lo+int(np.argmin(row[lo:hi+1]))+1.0
        s = min(s, k/16+slack)
        if s > pos:
            pos += min(s-pos, rate/16)
        out.append(int(min(max(np.ceil(pos+look)-1, 0), len(row)-1)))
    return np.array(out)


def main():
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if '"trace"' in l]
    rules = {
        'thr tau=0.25 (baseline)': lambda d, g: rule_threshold(d, g, .25),
        'thr tau=0.5': lambda d, g: rule_threshold(d, g, .5),
        'thr tau=1.0': lambda d, g: rule_threshold(d, g, 1.),
        'thr+next-closer K=1': lambda d, g: rule_next_closer(d, g, .25, 1),
        'thr+next-closer K=4': lambda d, g: rule_next_closer(d, g, .25, 4),
        'thr+next-closer K=8': lambda d, g: rule_next_closer(d, g, .25, 8),
        'thr+next-closer K=4 m=0.8': lambda d, g: rule_next_closer(d, g, .25, 4, .8),
        'thr0.5+next-closer K=4': lambda d, g: rule_next_closer(d, g, .5, 4),
        'pursuit (v2)': lambda d, g: rule_pursuit(d),
        'pursuit slack0 rate1.5': lambda d, g: rule_pursuit(d, 0., 1.5),
    }
    print(f'{len(rows)} traced episodes')
    print(f"{'rule':30s} {'ahead%':>7s} {'behind%':>8s} {'ok%':>6s} {'final T/M':>9s}")
    for name, fn in rules.items():
        ahead = behind = total = 0
        fin = []
        for r in rows:
            gap = np.array(r['trace'][0]['gap'])
            d = np.array([x['d'] for x in r['trace'][1:]])
            P = np.array(r['timeline']['placed'])[:len(d)]
            ref = ref_placed_table(r['ref_steps'], d.shape[1])
            T = fn(d, gap)
            rp = ref[T]
            ahead += (rp > P+1).sum()
            behind += (rp < P).sum()
            total += len(d)
            fin.append(T[-1]/(d.shape[1]-1))
        print(f'{name:30s} {100*ahead/total:7.1f} {100*behind/total:8.1f} {100*(total-ahead-behind)/total:6.1f} {np.mean(fin):9.2f}')


if __name__ == '__main__':
    main()
