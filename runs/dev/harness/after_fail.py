#!/usr/bin/env python
"""What happens after a failed grasp? (privileged logs, analysis only)

usage: after_fail.py RESULTS.jsonl
For every `grasp_failure`: hand distance to the goal zone at the failure and 50/100 steps later
(an empty hand travelling to the tower = 'empty carry'), the subgoal index then vs the reference
subgoal of the next lift, and the steps until the next grasp attempt / lift.
"""
import json
import sys
from pathlib import Path

import numpy as np

DEV = Path(__file__).resolve().parents[1]


def main():
    rs = [r for r in map(json.loads, open(sys.argv[1])) if 'events' in r]
    rows = []
    for r in rs:
        pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV/r['privfile'])
        hand = pv['hand']                     # (blocks, 3), at block boundaries (step = 5k)
        goal = np.array(r['goal_xy'])
        idx = np.array(r['timeline']['index'])
        ev = r['events']
        for n, e in enumerate(ev):
            if e['event'] != 'grasp_failure':
                continue
            k = min(len(hand) - 1, e['step'] // 5)
            d = lambda kk: float(np.linalg.norm(hand[min(len(hand) - 1, kk), :2] - goal))  # noqa: E731
            later = [x for x in ev[n + 1:] if x['event'] in ('grasp_attempt',)]
            lift = [x for x in ev[n + 1:] if x['event'] in ('lift', 'regrasp')]
            obj_xy = pv['object_pose'][e['step'], e['object'], :2]
            rows.append(dict(scene=r['scene'], step=e['step'], d0=d(k), d50=d(k + 10), d100=d(k + 20),
                             h0=float(hand[k, 2]), h50=float(hand[min(len(hand) - 1, k + 10), 2]),
                             obj_goal=float(np.linalg.norm(obj_xy - goal)),
                             next_attempt=(later[0]['step'] - e['step']) if later else None,
                             next_lift=(lift[0]['step'] - e['step']) if lift else None,
                             idx0=int(idx[k]), idx100=int(idx[min(len(idx) - 1, k + 20)])))
    if not rows:
        print('no grasp failures')
        return
    d0 = np.array([x['d0'] for x in rows])
    d50 = np.array([x['d50'] for x in rows])
    d100 = np.array([x['d100'] for x in rows])
    og = np.array([x['obj_goal'] for x in rows])
    print(f'{len(rows)} grasp failures in {len(rs)} episodes')
    print(f'hand-to-goal distance (cm): at failure {100 * np.median(d0):.1f}, +50 steps {100 * np.median(d50):.1f}, '
          f'+100 steps {100 * np.median(d100):.1f}; box-to-goal {100 * np.median(og):.1f}')
    toward = (d100 < d0 - .08)
    print(f'hand moved >=8 cm toward the goal zone within 100 steps (empty carry): {toward.mean():.2f}')
    na = [x['next_attempt'] for x in rows if x['next_attempt'] is not None]
    nl = [x['next_lift'] for x in rows if x['next_lift'] is not None]
    print(f'next grasp attempt after a failure: median {np.median(na):.0f} steps (n={len(na)}, none: '
          f'{len(rows) - len(na)}); next lift: median {np.median(nl):.0f} (n={len(nl)})')
    adv = np.array([x['idx100'] - x['idx0'] for x in rows])
    print(f'subgoal index advance in the 100 steps after a failure: mean {adv.mean():.2f}, '
          f'>=1: {(adv >= 1).mean():.2f}, >=2: {(adv >= 2).mean():.2f}')
    print(f'hand height at failure {100 * np.median([x["h0"] for x in rows]):.1f} cm, +50 steps '
          f'{100 * np.median([x["h50"] for x in rows]):.1f} cm')


if __name__ == '__main__':
    main()
