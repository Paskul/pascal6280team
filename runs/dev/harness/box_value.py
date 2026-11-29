"""Which box is attempted, and what each choice is worth (analysis only, privileged labels).
Per real attempt: box class (short/tall; unrotated at its start position / rotated / moved; on the tower top),
grasp success, and P(placed | attempt) = grasp ok and the following carry ends in a placement.
Headroom: attempts on a worse class while a better box (unrotated, at start, short if a short is left) was free.
Usage: box_value.py RUN.jsonl ..."""
import json, os, sys
import numpy as np
from collections import defaultdict
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def state(pose, t, o, gx, gy):
    if np.hypot(pose[t, o, 0] - gx, pose[t, o, 1] - gy) < .06:
        return 'tower'
    rot = abs((yaw(pose[t, o, 3:]) - yaw(pose[0, o, 3:]) + 45) % 90 - 45)
    mv = np.hypot(*(pose[t, o, :2] - pose[0, o, :2])) > .03
    up = pose[t, o, 2] > pose[0, o, 2] + .01          # tipped onto a side / resting on something
    if rot >= 5:
        return 'rotated'
    if mv or up:
        return 'moved'
    return 'fresh'


cls_n, cls_ok, cls_pl = defaultdict(int), defaultdict(int), defaultdict(int)
alt_better = defaultdict(int)
refnext = defaultdict(lambda: [0, 0, 0])
n_ep = 0
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        n_ep += 1
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        pv = np.load(pf)
        pose = pv['object_pose']
        gx, gy = r['goal_xy']
        ev = r['events']
        tall = [o['size'][2] > .07 for o in r['objects']]
        ref = r['ref_order']
        placed_before = []
        for a in attempts(r):
            if a['artifact']:
                continue
            t, o = a['step'], a['obj']
            st = state(pose, t, o, gx, gy)
            if st == 'tower':
                key = 'tower top'
            else:
                key = ('tall ' if tall[o] else 'short ') + st
            # placed after this attempt? the next event of this object after the lift
            pl = False
            if a['ok']:
                nx = next((e for e in ev if e['object'] == o and e['step'] > a['end'] and e['event'] in ('placement', 'drop', 'grasp_attempt')), None)
                pl = nx is not None and nx['event'] == 'placement'
            cls_n[key] += 1; cls_ok[key] += a['ok']; cls_pl[key] += pl
            # stack size now (placements so far that are still on the tower: approximate with tower occupancy)
            on_tower = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[t, j, 0] - gx, pose[t, j, 1] - gy) < .06]
            k = len(on_tower)
            nxt_ref = next((j for j in ref if j not in on_tower), None)
            if st != 'tower':
                rn = refnext[('ref next' if o == nxt_ref else 'other') + (' tall' if tall[o] else ' short') + ' ' + st]
                rn[0] += 1; rn[1] += a['ok']; rn[2] += pl
            # better alternative free at this moment?
            free = [j for j in range(pose.shape[1]) if j != o and state(pose, t, j, gx, gy) == 'fresh']
            fs = [j for j in free if not tall[j]]
            if key != 'tower top' and st != 'fresh' and free:
                alt_better[key + (' (fresh short free)' if fs else ' (fresh tall free)')] += 1
            if key == 'tall fresh' and fs:
                alt_better['tall fresh (fresh short free)'] += 1
            if key == 'tower top' and free:
                alt_better['tower top (fresh free)'] += 1

print(f'{n_ep} episodes')
print(f'{"class":18s} {"attempts":>8s} {"/ep":>5s} {"grasp":>6s} {"placed":>7s}')
for k in sorted(cls_n, key=lambda k: -cls_n[k]):
    print(f'{k:18s} {cls_n[k]:8d} {cls_n[k] / n_ep:5.2f} {cls_ok[k] / cls_n[k]:6.2f} {cls_pl[k] / cls_n[k]:7.2f}')
print('attempts on a worse box while a fresh one was free:')
for k in sorted(alt_better):
    print(f'  {k:40s} {alt_better[k]:5d} ({alt_better[k] / n_ep:.2f}/ep)')
print('by reference-next vs other box (excluding tower top):')
for k in sorted(refnext):
    n, ok, pl = refnext[k]
    print(f'  {k:28s} n={n:4d} grasp {ok / n:.2f} placed {pl / n:.2f}')
