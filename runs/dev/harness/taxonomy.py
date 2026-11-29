#!/usr/bin/env python
"""Failure taxonomy from privileged logs (nbeval.py --privlog). Analysis only.

usage: taxonomy.py RESULTS.jsonl [--detail]

Uses the repo's own event labels (assignment/training/data/signals.events): grasp_attempt, lift,
regrasp, grasp_failure, placement (released object joins the goal-zone structure), drop (it does
not), collapse, ground_fall. "count" is the scored tower size (largest connected goal-zone stack).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DEV = Path(__file__).resolve().parents[1]


def load(path):
    return [r for r in map(json.loads, open(path)) if 'scene' in r and 'events' in r]


def tower_top(pose, bounds, count_members):
    """xy of the highest member box (by top face) among `count_members` indices."""
    j = max(count_members, key=lambda i: bounds[i, 1, 2])
    return pose[j, :2], bounds[j, 1, 2], j


def analyse(r, detail=False):
    ev = r['events']
    pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV/r['privfile'])
    pose, bounds = pv['object_pose'], pv['object_bounds']
    support, tsup = pv['object_support'], pv['object_table_support']
    hand_c = pv['object_hand_contacts']
    gx, gy = r['goal_xy']
    half = r['half']
    count_tl = np.array(r['timeline']['count'])            # per block (step = 5*k), before the block
    peak = r['placed']
    out = dict(scene=r['scene'], peak=peak, ref=r['ref_order'])

    # which object became the k-th counted box: first time count increases, the newly counted object
    def members_at(t):
        """Goal-zone, hands-free, table-rooted structure members at step t (approx. of signals.structure)."""
        free = (hand_c[t] == 0) & (pv['object_ground_contacts'][t] == 0)
        inzone = ((bounds[t, :, 0, :2] >= np.array([gx, gy]) - half) &
                  (bounds[t, :, 1, :2] <= np.array([gx, gy]) + half)).all(-1)
        mem = tsup[t] & inzone & free
        todo = list(np.flatnonzero(mem))
        while todo:
            for j in np.flatnonzero(support[t][todo.pop()] & free & ~mem):
                mem[j] = True
                todo.append(j)
        return mem

    # sequence of lifted objects (lift or regrasp) = the boxes the agent chose to carry, in order
    carried = [e['object'] for e in ev if e['event'] in ('lift', 'regrasp')]
    placed_objs = [e for e in ev if e['event'] == 'placement']
    drops = [e for e in ev if e['event'] == 'drop']
    out['n'] = Counter(e['event'] for e in ev)
    # first object carried after the first placement event, vs the reference's second box
    first_place = placed_objs[0] if placed_objs else None
    out['first_obj_ok'] = (carried[0] == r['ref_order'][0]) if carried else None
    if first_place:
        after = [e for e in ev if e['step'] > first_place['step']]
        nxt = [e['object'] for e in after if e['event'] in ('grasp_attempt',)]
        nxt_lift = [e['object'] for e in after if e['event'] in ('lift', 'regrasp')]
        out['box1_obj'] = first_place['object']
        out['box1_is_ref1'] = first_place['object'] == r['ref_order'][0]
        # reference's next box = first ref object that isn't the placed one
        ref_next = [o for o in r['ref_order'] if o != first_place['object']][0]
        out['next_attempt_obj_is_refnext'] = (nxt[0] == ref_next) if nxt else None
        out['next_lift_obj_is_refnext'] = (nxt_lift[0] == ref_next) if nxt_lift else None
        out['after1'] = Counter(e['event'] for e in after if True)
        out['t_first_place'] = first_place['step']
        out['t_next_attempt'] = (after[[e['event'] for e in after].index('grasp_attempt')]['step']
                                 if any(e['event'] == 'grasp_attempt' for e in after) else None)
        lifts = [e for e in after if e['event'] in ('lift', 'regrasp')]
        out['t_next_lift'] = lifts[0]['step'] if lifts else None
    # release geometry for every drop/placement after the first placement: horizontal offset of the
    # released box from the top of the existing tower (members just before release, excluding the box)
    rel = []
    for e in ev:
        if e['event'] not in ('drop', 'placement') or not first_place or e['step'] <= first_place['step']:
            continue
        t, o = e['step'], e['object']
        t0 = max(0, t - 1)
        mem = members_at(t0)
        mem[o] = False
        if not mem.any():
            rel.append(dict(event=e['event'], step=t, obj=o, offset=None, note='no tower'))
            continue
        xy, top, j = tower_top(pose[t0], bounds[t0], list(np.flatnonzero(mem)))
        off = float(np.linalg.norm(pose[t0, o, :2] - xy))
        width = float(bounds[t0, j, 1, 0] - bounds[t0, j, 0, 0])
        bot = float(bounds[t0, o, 0, 2])
        # count right after settling: did the tower grow?
        k_after = min(len(count_tl) - 1, (t + 40) // 5)
        k_before = max(0, t // 5 - 1)
        rel.append(dict(event=e['event'], step=t, obj=o, offset=round(off, 4), width=round(width, 4),
                        gap=round(bot - top, 4), grew=int(count_tl[k_after] > count_tl[k_before])))
    out['releases'] = rel
    return out


def main():
    rows = load(sys.argv[1])
    detail = '--detail' in sys.argv
    res = [analyse(r, detail) for r in rows]
    peaks = np.array([x['peak'] for x in res])
    print(f'{len(res)} episodes, mean peak {peaks.mean():.3f}; >=1..4: '
          + ' '.join(f'{(peaks >= k).mean():.2f}' for k in range(1, 5))
          + f'; P(2|1) {(peaks >= 2).sum() / max(1, (peaks >= 1).sum()):.2f}')
    tot = Counter()
    for x in res:
        tot.update(x['n'])
    print('event totals:', dict(tot))
    have1 = [x for x in res if 't_first_place' in x]
    print(f'\nfirst placement event in {len(have1)} episodes (median step '
          f'{np.median([x["t_first_place"] for x in have1]):.0f}); its object is the reference box 1 in '
          f'{np.mean([x["box1_is_ref1"] for x in have1]):.2f}')
    a = [x['next_attempt_obj_is_refnext'] for x in have1 if x['next_attempt_obj_is_refnext'] is not None]
    l = [x['next_lift_obj_is_refnext'] for x in have1 if x['next_lift_obj_is_refnext'] is not None]
    print(f'after it: next grasp attempt is on the reference next box {np.mean(a):.2f} (n={len(a)}); '
          f'next lifted box is the reference next box {np.mean(l):.2f} (n={len(l)})')
    stuck = [x for x in have1 if x['peak'] == 1]
    print(f'\n== {len(stuck)} episodes stuck at 1 box (first placement happened) ==')
    agg = Counter()
    for x in stuck:
        agg.update(x['after1'])
    print('events after first placement (total):', dict(agg))
    no_lift = sum(1 for x in stuck if x['t_next_lift'] is None)
    no_att = sum(1 for x in stuck if x['t_next_attempt'] is None)
    print(f'no further grasp attempt: {no_att}; attempts but never lifted again: {no_lift - no_att}; '
          f'lifted again: {len(stuck) - no_lift}')
    gaps = [x['t_next_attempt'] - x['t_first_place'] for x in have1 if x['t_next_attempt'] is not None]
    gl = [x['t_next_lift'] - x['t_first_place'] for x in have1 if x['t_next_lift'] is not None]
    print(f'steps from 1st placement to next attempt: median {np.median(gaps):.0f}, to next lift: median '
          f'{np.median(gl):.0f}')
    # release geometry
    rel = [y for x in res for y in x['releases'] if y['offset'] is not None]
    print(f'\n== {len(rel)} releases over/near an existing tower (after the first placement) ==')
    for name in ('placement', 'drop'):
        sub = [y for y in rel if y['event'] == name]
        if not sub:
            continue
        off = np.array([y['offset'] for y in sub])
        grew = np.array([y['grew'] for y in sub])
        print(f'{name:9s} n={len(sub):3d}  tower grew {grew.mean():.2f}  offset from tower top (cm): '
              f'median {100 * np.median(off):.1f}, <2cm {np.mean(off < .02):.2f}, 2-4cm '
              f'{np.mean((off >= .02) & (off < .04)):.2f}, 4-8cm {np.mean((off >= .04) & (off < .08)):.2f}, '
              f'>8cm {np.mean(off >= .08):.2f}')
    # outcome of releases by offset bucket
    off = np.array([y['offset'] for y in rel])
    grew = np.array([y['grew'] for y in rel])
    for lo, hi in ((0, .01), (.01, .02), (.02, .03), (.03, .05), (.05, .1), (.1, 9)):
        m = (off >= lo) & (off < hi)
        if m.any():
            print(f'  offset {100 * lo:4.0f}-{100 * hi:<4.0f}cm: n={m.sum():3d}, tower grew {grew[m].mean():.2f}')
    if detail:
        for x in res:
            print(x['scene'], x['peak'], dict(x['n']), [(y['event'], y['step'], y['obj'], y['offset'], y.get('grew'))
                                                       for y in x['releases']])


if __name__ == '__main__':
    main()
