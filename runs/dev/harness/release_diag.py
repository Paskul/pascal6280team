#!/usr/bin/env python
"""Why do releases onto an existing tower fail?  (analysis only, privileged logs)

For every release (repo event 'placement' or 'drop') onto an existing tower:
  - true horizontal offset of the released box from the tower's top box, at the release and 1..15 blocks
    before it (one block = 5 control steps = one agent call);
  - the released box's tilt and the top box's tilt at the release; vertical gap (box bottom - tower top);
  - place_fix trace (r8h_dev): when a 'fix' fired in this hold, the agent's estimated offset vs the true
    offset at that call, and the true offset 2 / 4 blocks after it;
  - the agent's remembered tower top ('pf':'top' xy) vs the true top box xy at the release.
Usage: release_diag.py RUN.jsonl [RUN2.jsonl ...] [--rows]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from taxonomy import load  # noqa: E402


def tilt_deg(q):
    """Angle between the body z axis and world z (deg)."""
    w, x, y, z = q
    zz = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def members_at(pv, t, gx, gy, half):
    bounds, support, tsup = pv['object_bounds'], pv['object_support'], pv['object_table_support']
    free = (pv['object_hand_contacts'][t] == 0) & (pv['object_ground_contacts'][t] == 0)
    inzone = ((bounds[t, :, 0, :2] >= np.array([gx, gy]) - half) &
              (bounds[t, :, 1, :2] <= np.array([gx, gy]) + half)).all(-1)
    mem = tsup[t] & inzone & free
    todo = list(np.flatnonzero(mem))
    while todo:
        for j in np.flatnonzero(support[t][todo.pop()] & free & ~mem):
            mem[j] = True
            todo.append(j)
    return mem


def releases(r):
    pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
    pose, bounds = pv['object_pose'], pv['object_bounds']
    gx, gy = r['goal_xy']
    half = r['half']
    tall = [o['size'][2] > .07 for o in r['objects']]
    edge = [o['size'][0] for o in r['objects']]
    count_tl = np.array(r['timeline']['count'])
    trace = r.get('trace') or []
    fixes = [d for d in trace if d.get('pf') == 'fix']
    tops = [d for d in trace if d.get('pf') == 'top']
    out = []
    prev_rel = 0
    for e in r['events']:
        if e['event'] not in ('drop', 'placement'):
            continue
        t, o = e['step'], e['object']
        t0 = max(0, t - 1)
        mem = members_at(pv, t0, gx, gy, half)
        mem[o] = False
        if not mem.any():
            prev_rel = t
            continue
        js = list(np.flatnonzero(mem))
        j = max(js, key=lambda i: bounds[t0, i, 1, 2])
        top_xy, top_z = pose[t0, j, :2], bounds[t0, j, 1, 2]

        def off_at(s):
            s = int(np.clip(s, 0, len(pose) - 1))
            return float(np.linalg.norm(pose[s, o, :2] - pose[s, j, :2]))
        offs = [off_at(t0 - 5 * k) for k in range(16)]
        vec = pose[t0, o, :2] - top_xy
        k_after = min(len(count_tl) - 1, (t + 40) // 5)
        k_before = max(0, t // 5 - 1)
        grew = int(count_tl[k_after] > count_tl[k_before])
        row = dict(scene=r['scene'], seed=r['sample_seed'], step=t, obj=o, event=e['event'], grew=grew,
                   tall=tall[o], top_tall=tall[j], edge=edge[o], top_edge=edge[j], n_tower=len(js),
                   off=offs[0], offs=offs, vec=vec.tolist(), tilt=tilt_deg(pose[t0, o, 3:]),
                   top_tilt=tilt_deg(pose[t0, j, 3:]), gap=float(bounds[t0, o, 0, 2] - top_z))
        # place_fix events within this hold (between the previous release and this one)
        fx = [d for d in fixes if prev_rel < 5 * d['k'] <= t]
        if fx:
            d = fx[-1]
            s = 5 * d['k']
            row['fix_k_before'] = (t - s) / 5
            row['fix_est'] = float(np.hypot(*d['off']))
            row['fix_true'] = off_at(s)
            # direction agreement between estimate and truth
            tv = pose[s, o, :2] - pose[s, j, :2]
            ev_ = np.array(d['off'])
            row['fix_cos'] = float(tv @ ev_ / (np.linalg.norm(tv) * np.linalg.norm(ev_) + 1e-9))
            row['fix_err'] = float(np.linalg.norm(tv - ev_))
            nb = int(d.get('blocks', 2))
            row['after_fix'] = off_at(s + 5 * (nb + 1))
            row['after_fix4'] = off_at(s + 5 * (nb + 3))
        tp = [d for d in tops if prev_rel < 5 * d['k'] <= t]
        if tp:
            row['top_est_err'] = float(np.linalg.norm(np.array(tp[-1]['xy']) - top_xy))
        out.append(row)
        prev_rel = t
    return out


def q(a, p=(25, 50, 75)):
    a = np.asarray([x for x in a if x is not None], float)
    if not len(a):
        return '-'
    return ' / '.join(f'{np.percentile(a, x) * 100:.1f}' for x in p) + f' (n={len(a)})'


def main():
    paths = [a for a in sys.argv[1:] if not a.startswith('--')]
    rows = []
    for p in paths:
        for r in load(p):
            rows += releases(r)
    ok = [x for x in rows if x['grew']]
    bad = [x for x in rows if not x['grew']]
    print(f'{len(rows)} releases onto a tower: grew {len(ok)}, failed {len(bad)} ({len(bad) / max(1, len(rows)):.2f})')
    for name, grp in (('grew', ok), ('failed', bad)):
        print(f'\n== {name}: tall {np.mean([x["tall"] for x in grp]):.2f}, top tall {np.mean([x["top_tall"] for x in grp]):.2f}')
        for k in (0, 2, 4, 8, 12):
            print(f'   offset {k:2d} blocks before release (cm, q25/50/75): {q([x["offs"][k] for x in grp])}')
        print(f'   tilt at release (deg): {q([x["tilt"] / 100 for x in grp])}')
        print(f'   top-box tilt (deg): {q([x["top_tilt"] / 100 for x in grp])}')
        print(f'   gap box bottom - tower top (cm): {q([x["gap"] for x in grp])}')
        fx = [x for x in grp if 'fix_est' in x]
        if fx:
            print(f'   fixes in hold: {len(fx)} of {len(grp)}; blocks before release {q([x["fix_k_before"] / 100 for x in fx])}')
            print(f'     est offset {q([x["fix_est"] for x in fx])}; true offset at fix {q([x["fix_true"] for x in fx])}')
            print(f'     |est - true| {q([x["fix_err"] for x in fx])}; cos(est, true) {q([x["fix_cos"] / 100 for x in fx])}')
            print(f'     true offset after fix (+1 blk) {q([x["after_fix"] for x in fx])}; (+3 blk) {q([x["after_fix4"] for x in fx])}')
        te = [x['top_est_err'] for x in grp if 'top_est_err' in x]
        if te:
            print(f'   remembered tower top vs true top box (cm): {q(te)}')
    # growth by class
    print('\nGrowth by held/top class:')
    by = defaultdict(list)
    for x in rows:
        by[(('T' if x['tall'] else 'S') + ' on ' + ('T' if x['top_tall'] else 'S'))].append(x['grew'])
    for k, v in sorted(by.items()):
        print(f'   {k}: {np.mean(v):.2f} (n={len(v)})')
    by = defaultdict(list)
    for x in rows:
        by[x['n_tower']].append(x['grew'])
    print('Growth by tower size before release:', {k: (round(float(np.mean(v)), 2), len(v)) for k, v in sorted(by.items())})
    by = defaultdict(list)
    for x in rows:
        by[round(x['top_edge'] * 1000)].append(x['grew'])
    print('Growth by top-box edge (mm):', {k: (round(float(np.mean(v)), 2), len(v)) for k, v in sorted(by.items())})
    by = defaultdict(list)
    for x in rows:
        by[(round(x['edge'] * 1000), round(x['top_edge'] * 1000))].append(x['grew'])
    print('Growth by (held edge, top edge):', {k: (round(float(np.mean(v)), 2), len(v)) for k, v in sorted(by.items())})
    if '--rows' in sys.argv:
        for x in bad:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k != 'offs'})


if __name__ == '__main__':
    main()
