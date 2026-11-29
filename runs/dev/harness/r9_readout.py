#!/usr/bin/env python
"""Round-9 mechanism readout (analysis only, privileged logs), arm vs control on their common episodes.
  - hover after each stage move: true hand point - true box, per start slot; grasp success; drop per lift
    (short / tall);
  - releases onto an existing tower: count, failure rate, offset at the policy's opening onset;
  - release gate fires ('rg':'fix' trace events): per episode, true offset before / 3 blocks after the fix, and
    whether that hold's release grew the tower; collapses per episode.
usage: r9_readout.py CTRL.jsonl ARM.jsonl"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from release_diag import members_at  # noqa: E402

OM = np.array([-0.034, 0.006])
U = np.array([0.239, 0.051, 0.202, 0.088, -0.185, 0.193, 0.215, 0.229, 0.153, 0.181, 0.004, 0.476, -0.042,
              0.166, -0.006, 0.402, 0.264, -0.056, 0.210, -0.188, 0.138, 0.277], np.float32)


def load(p):
    return {(r['scene'], r['sample_seed']): r for r in map(json.loads, open(p)) if 'scene' in r and 'events' in r}


def analyse(r):
    pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
    pose, hand, bounds, acts = pv['object_pose'], pv['hand'], pv['object_bounds'], pv['actions']
    ev, tr = r['events'], r.get('trace') or []
    out = dict(hov=[], rel=[], fix=[], collapses=sum(e['event'] == 'collapse' for e in ev),
               drops=sum(e['event'] == 'drop' for e in ev), placed=r['placed'])
    # stage moves -> hover, grasp, carry outcome
    for d in [d for d in tr if d.get('sm') == 'move']:
        kk = d['k'] + d['blocks']
        if kk >= len(hand):
            continue
        tb = np.array(d['tgt'][:2]) - OM
        o = int(np.argmin(np.linalg.norm(pose[5 * d['k'], :, :2] - tb, axis=1)))
        x0, y0 = pose[0, o, :2]
        slot = ('far' if x0 < -0.25 else 'near') + ('-' if y0 < 0 else '+')
        att = next((e for e in ev if e['step'] > 5 * kk and e['event'] == 'grasp_attempt'), None)
        ok = drop = None
        if att is not None and att['object'] == o:
            i = ev.index(att)
            res = next((x for x in ev[i + 1:] if x['object'] == o and x['event'] in ('lift', 'grasp_failure')), None)
            ok = bool(res and res['event'] == 'lift')
            if ok:
                j = ev.index(res)
                nxt = next((x['event'] for x in ev[j + 1:] if x['object'] == o and x['event'] in ('placement', 'drop', 'grasp_attempt')), 'none')
                drop = nxt == 'drop'
        out['hov'].append(dict(slot=slot, tall=r['objects'][o]['size'][2] > .07, hov=hand[kk, :2] - pose[5 * kk, o, :2],
                               ok=ok, drop=drop))
    # releases onto a tower
    fcmd = (acts[:, :, 3:] @ U).mean(1)
    cnt = r['timeline']['count']
    g = np.array(r['goal_xy'])
    for e in ev:
        if e['event'] not in ('drop', 'placement'):
            continue
        t, o = e['step'], e['object']
        t0 = max(0, t - 1)
        mem = members_at(pv, t0, *g, r['half'])
        mem[o] = False
        if not mem.any():
            continue
        js = list(np.flatnonzero(mem))
        j = max(js, key=lambda i: bounds[t0, i, 1, 2])
        kr = t // 5
        grew = int(cnt[min(len(cnt) - 1, (t + 40) // 5)] > cnt[max(0, kr - 1)])
        ks = [kk for kk in range(max(0, kr - 20), min(len(fcmd), kr + 1)) if fcmd[kk] < -0.15]
        off = None
        if ks:
            k = ks[-1]
            while k - 1 in ks:
                k -= 1
            s = min(t0, 5 * k)
            off = float(np.linalg.norm(pose[s, o, :2] - pose[s, j, :2]))
        out['rel'].append(dict(grew=grew, off=off, step=t, obj=o, top=j))
    # gate fixes
    for d in [d for d in tr if d.get('rg') == 'fix']:
        s = 5 * d['k']
        if s >= len(pose):
            continue
        # held object: the one in hand contact, highest
        held = [o for o in range(pose.shape[1]) if pv['object_hand_contacts'][s, o] > 0]
        if not held:
            out['fix'].append(dict(none=True))
            continue
        o = max(held, key=lambda i: pose[s, i, 2])
        mem = members_at(pv, s, *g, r['half'])
        mem[o] = False
        if not mem.any():
            out['fix'].append(dict(none=True))
            continue
        js = list(np.flatnonzero(mem))
        j = max(js, key=lambda i: bounds[s, i, 1, 2])
        tv = pose[s, o, :2] - pose[s, j, :2]
        s2 = min(len(pose) - 1, s + 5 * (d['blocks'] + 1))
        after = float(np.linalg.norm(pose[s2, o, :2] - pose[s2, j, :2]))
        est = np.array(d['off'])                     # top - box (the shift applied)
        rel = next((x for x in out['rel'] if x['obj'] == o and x['step'] > s), None)
        out['fix'].append(dict(none=False, before=float(np.linalg.norm(tv)), after=after,
                               err=float(np.linalg.norm(-tv - est)), grew=rel['grew'] if rel else None))
    return out


def summary(name, A):
    hov = [h for a in A for h in a['hov']]
    print(f'== {name}: {len(A)} episodes, boxes {np.mean([a["placed"] for a in A]):.2f}, drops/ep '
          f'{np.mean([a["drops"] for a in A]):.2f}, collapses/ep {np.mean([a["collapses"] for a in A]):.2f}')
    for tall in (False, True):
        H = [h for h in hov if h['tall'] == tall and h['ok'] is not None]
        lifts = [h for h in H if h['ok']]
        print(f'   {"tall " if tall else "short"}: moves {len(H)}, grasp {np.mean([h["ok"] for h in H]):.3f}, '
              f'drop|lift {np.mean([h["drop"] for h in lifts]):.3f} ({sum(h["drop"] for h in lifts)}/{len(lifts)})')
        by = defaultdict(list)
        for h in H:
            by[h['slot']].append(h)
        print('      hover (cm) by slot:', {s: tuple(np.round(100 * np.mean([h['hov'] for h in v], 0), 2)) for s, v in sorted(by.items())})
    rel = [x for a in A for x in a['rel']]
    offs = [x['off'] for x in rel if x['off'] is not None]
    print(f'   releases onto a tower {len(rel)} ({len(rel) / len(A):.2f}/ep), failed {1 - np.mean([x["grew"] for x in rel]):.3f}; '
          f'offset at onset q50/q90 {np.percentile(100 * np.array(offs), [50, 90]).round(2) if offs else "-"} cm; '
          f'> 3 cm {np.mean(np.array(offs) > .03) if offs else 0:.3f}')
    fx = [f for a in A for f in a['fix']]
    if fx:
        ok = [f for f in fx if not f['none']]
        print(f'   gate fixes {len(fx)} ({len(fx) / len(A):.2f}/ep), with a box over a tower {len(ok)}; true offset before '
              f'q50 {np.percentile([100 * f["before"] for f in ok], 50):.1f}, after q50 {np.percentile([100 * f["after"] for f in ok], 50):.1f} cm; '
              f'shift error q50 {np.percentile([100 * f["err"] for f in ok], 50):.1f}; release grew {np.mean([f["grew"] for f in ok if f["grew"] is not None]):.2f}; '
              f'before > 3 cm: {sum(f["before"] > .03 for f in ok)}, < 1.5 cm: {sum(f["before"] < .015 for f in ok)}')


def main():
    C, X = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(C) & set(X))
    summary('control ' + Path(sys.argv[1]).stem, [analyse(C[k]) for k in keys])
    summary('arm ' + Path(sys.argv[2]).stem, [analyse(X[k]) for k in keys])


if __name__ == '__main__':
    main()
