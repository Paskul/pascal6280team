"""(A) When does a failed grasp rotate its box? Yaw change (mod 90, from the attempt start) at the failure label,
and 25 / 50 / 100 steps later, plus whether the hand still touches the box after the label.
(B) Tall-box grasp height vs slips: hand height above the box bottom at the lift, as a fraction of the box height,
and the carry outcome (placement / slip far from the goal / drop near the goal).
Analysis only (privileged labels). Usage: fail_rot_timing.py RUN.jsonl ..."""
import json, os, sys
import numpy as np
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def dyaw(pose, t0, t, o):
    return abs((yaw(pose[t, o, 3:]) - yaw(pose[t0, o, 3:]) + 45) % 90 - 45)


A = []
B = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        pv = np.load(pf)
        pose, hc, hand, bnd = pv['object_pose'], pv['object_hand_contacts'], pv['hand'], pv['object_bounds']
        T = pose.shape[0]
        gx, gy = r['goal_xy']
        ev = r['events']
        for a in attempts(r):
            if a['artifact'] or a['ok']:
                continue
            o, t0, t1 = a['obj'], a['step'], a['end']
            if np.hypot(pose[t0, o, 0] - gx, pose[t0, o, 1] - gy) < .06:
                continue
            row = [dyaw(pose, t0, min(T - 1, t), o) for t in (t1, t1 + 25, t1 + 50, t1 + 100)]
            touch_after = int((hc[t1:min(T, t1 + 50), o] > 0).sum())
            # hand height above the box top at the failure label
            hz = hand[min(len(hand) - 1, t1 // 5), 2] - bnd[t1, o, 1, 2]
            A.append(row + [touch_after, hz, t1 - t0])
        for i, e in enumerate(ev):
            if e['event'] != 'lift':
                continue
            o, s = e['object'], e['step']
            tall = r['objects'][o]['size'][2] > .07
            end = next((f for f in ev[i + 1:] if f['object'] == o and f['event'] in ('placement', 'drop')), None)
            if end is None:
                continue
            xy = pose[end['step'], o, :2]
            far = np.hypot(xy[0] - gx, xy[1] - gy) > .08
            out = 'place' if end['event'] == 'placement' else ('slip' if far else 'drop@tower')
            # height of the hand above the box bottom, relative to the box height, at the lift and 3 blocks before
            hb = s // 5
            rel = (hand[hb, 2] - bnd[s, o, 0, 2]) / max(1e-3, bnd[s, o, 1, 2] - bnd[s, o, 0, 2])
            relp = (hand[max(0, hb - 3), 2] - bnd[max(0, s - 15), o, 0, 2]) / max(1e-3, bnd[s, o, 1, 2] - bnd[s, o, 0, 2])
            off = np.hypot(*(hand[hb, :2] - pose[s, o, :2]))
            B.append((tall, rel, relp, out, off))

A = np.array(A)
print(f'(A) {len(A)} failed attempts (off the tower). Box yaw change from the attempt start, share >= 5 deg:')
for j, lab in enumerate(('at the failure label', '+25 steps', '+50 steps', '+100 steps')):
    print(f'    {lab:22s} {np.mean(A[:, j] >= 5):.2f}  (median {np.median(A[:, j]):.1f} deg)')
rot100 = A[:, 3] >= 5
print(f'    of those rotated >= 5 deg at +100: already at the label {np.mean(A[rot100, 0] >= 5):.2f}, '
      f'by +25 {np.mean(A[rot100, 1] >= 5):.2f}, by +50 {np.mean(A[rot100, 2] >= 5):.2f}')
print(f'    hand touches the box in the 50 steps after the label: {np.mean(A[:, 4] > 0):.2f} of failures '
      f'(median {np.median(A[A[:, 4] > 0, 4]):.0f} steps when it does)')
print(f'    rotated at +100 if touching after the label {np.mean(rot100[A[:, 4] > 0]):.2f} vs not {np.mean(rot100[A[:, 4] == 0]):.2f}')
print(f'    attempt duration median {np.median(A[:, 6]):.0f} steps; hand above the box top at the label, median {np.median(A[:, 5]) * 100:.1f} cm')

print('(B) carries after a lift: grasp height = (hand z - box bottom) / box height at the lift step')
for tall in (False, True):
    rows = [b for b in B if b[0] == tall]
    rel = np.array([b[1] for b in rows]); out = np.array([b[3] for b in rows])
    print(f'  {"tall" if tall else "short"} boxes: {len(rows)} carries; place {np.mean(out == "place"):.2f}, slip {np.mean(out == "slip"):.2f}, drop@tower {np.mean(out == "drop@tower"):.2f}')
    qs = np.quantile(rel, [0, .25, .5, .75, 1])
    for lo, hi in zip(qs[:-1], qs[1:]):
        s = (rel >= lo) & (rel <= hi)
        print(f'    rel height [{lo:.2f},{hi:.2f}]: n={int(s.sum()):3d} place {np.mean(out[s] == "place"):.2f} slip {np.mean(out[s] == "slip"):.2f} drop@tower {np.mean(out[s] == "drop@tower"):.2f}')
