"""Offline validation of the direct alignment correction (al_act) and guarded variants, on episodes saved with frames
(analysis only, privileged labels used only to SCORE the estimate). Per block b (the agent's call b): the in-episode
pixel-per-command map from the executed blocks so far, the hand-minus-box vector of the blob touching the hand vs the
colour's reference vector, and the 3D command that cancels it (horizontal part = the correction al_act would add).
The truth: hand xy - (nearest free box xy + IDEAL offset); the needed correction is minus that.
usage: ac_replay.py RESULTS.jsonl"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7h_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _al_touching = A._al_touching
    _al_init = A._al_init
    _sv_hand = A._sv_hand


rows = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    act, hand, pose, hc = pv['actions'], pv['hand'], pv['object_pose'], pv['object_hand_contacts']
    i = seeds.index(r['scene']); n = int(g['sub_count'][i])
    d = D()
    d.vgoals = [np.asarray(f) for f in g['sub_frames'][i, :n]]
    d.vinit_frame = np.asarray(g['init_frames'][i])
    d._al_init()
    tall = [o['size'][2] > .07 for o in r['objects']]
    att = [a for a in attempts(r) if not a['artifact']]
    pairs, prev = [], None
    for b in range(min(len(fr), len(act))):
        f = fr[b][:128]
        h = d._sv_hand(f)
        if h is not None and prev is not None and b > 0:
            w = np.clip(act[b - 1, :, :3], -1, 1).sum(0)
            dd = h - prev
            if np.abs(w).sum() > 0.05 and np.abs(dd).max() < 15:
                pairs = (pairs + [(w, dd)])[-80:]
        prev = h
        if len(pairs) < 20:
            continue
        s = 5 * b
        held = (hc[s] > 0).any() and pose[s, :, 2].max() > 0.06
        if held:
            continue
        W = np.stack([p[0] for p in pairs]); Dm = np.stack([p[1] for p in pairs])
        M = np.linalg.solve(W.T @ W + 0.5 * np.eye(3), W.T @ Dm).T
        live = d._al_touching(f)
        errs = [(float(np.linalg.norm(v[[0, 1, 4, 5]] - d.al_ideal[c])), v[[0, 1, 4, 5]] - d.al_ideal[c], c)
                for c, v in live.items() if c in d.al_ideal]
        if not errs:
            continue
        mis, e, col = min(errs, key=lambda t: t[0])
        dw = np.linalg.lstsq(M, -e, rcond=None)[0]
        est = dw[:2] * 1.5                                  # cm, command axes
        # truth: nearest free box (on the table) to the hand
        cand = [o for o in range(pose.shape[1]) if pose[s, o, 2] < 0.06]
        if not cand:
            continue
        o = min(cand, key=lambda o: np.linalg.norm(hand[b, :2] - pose[s, o, :2]))
        dev = (hand[b, :2] - pose[s, o, :2] - IDEAL[tall[o]]) * 100
        dist = float(np.linalg.norm(hand[b, :2] - pose[s, o, :2]) * 100)
        az = float(np.clip(act[b, :, 2], -1, 1).mean())
        closing = float((np.clip(act[b, :, 3:], -1, 1) @ A._SQ_U).mean())
        nxt = [a for a in att if a['step'] >= s]
        soon = bool(nxt) and nxt[0]['step'] - s <= 30 and nxt[0]['obj'] == o
        rows.append((mis, *est, *(-dev), dist, az, closing, soon, hand[b, 2]))
R = np.array(rows, float)
mis, est, need, dist, az, closing, soon, hz = R[:, 0], R[:, 1:3], R[:, 3:5], R[:, 5], R[:, 6], R[:, 7], R[:, 8] == 1, R[:, 9]
hcm = np.linalg.norm(est, axis=1); ncm = np.linalg.norm(need, axis=1)
cos = (est * need).sum(1) / (hcm * ncm + 1e-9)


def report(name, sel):
    k = sel.sum()
    if k == 0:
        print(f'{name:58s} n=0'); return
    print(f'{name:58s} n={k:4d} ({k / len(R):.2f}) est {np.median(hcm[sel]):4.1f} cm, needed {np.median(ncm[sel]):4.1f} cm, '
          f'cos med {np.median(cos[sel]):+.2f}, cos>0.5 {np.mean(cos[sel] > .5):.2f}; attempt within 30 steps on it {np.mean(soon[sel]):.2f}; '
          f'after correction |need-est| med {np.median(np.linalg.norm(need[sel] - np.clip(hcm[sel], 0, 3)[:, None] * est[sel] / (hcm[sel, None] + 1e-9), axis=1)):.1f} cm')


base = (closing <= 0.1)
print(f'{len(R)} candidate calls (no box held, a box blob touches the hand, map ready)')
report('al_act as run (mis > 6 px, est >= 1 cm, not closing)', base & (mis > 6) & (hcm >= 1))
report('  + hand within 4 cm of a box (privileged check, analysis)', base & (mis > 6) & (hcm >= 1) & (dist < 4 + 3.6))
report('guard: est 1-3 cm', base & (mis > 6) & (hcm >= 1) & (hcm <= 3))
report('guard: est 1-3 cm, descending (a_z < -0.05)', base & (mis > 6) & (hcm >= 1) & (hcm <= 3) & (az < -0.05))
report('guard: est 1-3 cm, attempt within 30 steps (oracle timing)', base & (mis > 6) & (hcm >= 1) & (hcm <= 3) & soon)
report('all calls with an attempt within 30 steps on that box', base & soon)
report('  same, est 1-3 cm', base & soon & (hcm >= 1) & (hcm <= 3))
