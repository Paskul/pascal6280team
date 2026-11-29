"""Route 2 offline check (analysis only; privileged labels only to SCORE). Before each release onto an existing tower
(placement, or drop within 8 cm of the goal), BACK blocks before the release: v = hand centroid - remembered tower-top
centroid (per view; the top rows of the agent's tower mask, remembered from the last frame where the hand was clear
of the tower). Leave-one-episode-out ridge fit of the needed correction (privileged: -(held box xy - tower top xy),
cm) on [v, 1]: R^2 and cosine. Also the same with the expert reference (hand - tower top in the expert's subgoal frame
just before its own release onto a tower of the same height) and the in-episode map (training-free estimate).
usage: tower_replay.py FRAMES.jsonl [...]"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO)
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7n_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
BACK = int(os.environ.get('BACK', 3))


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _zones = A._zones
    _tower_height = A._tower_height
    _al_view = A._al_view
    _sv_hand = A._sv_hand


def top_centroid(tm):
    ys, xs = np.nonzero(tm)
    if len(ys) < 6:
        return None
    t = ys.min()
    sel = ys <= t + 3
    return np.array([ys[sel].mean(), xs[sel].mean()])


rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        ff = pf.replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        pv, fr = np.load(pf), np.load(ff)['frames']
        pose, bounds, act = pv['object_pose'], pv['object_bounds'], pv['actions']
        d = D(); d.vzones = d._zones(np.asarray(g['init_frames'][seeds.index(r['scene'])]))
        gx, gy = r['goal_xy']
        mem = [None, None]; mem_by_block = []; hands = []
        for b in range(len(fr)):
            masks = []
            h, clear = d._tower_height(fr[b][:128], masks)
            if clear and len(masks) == 2:
                for i in range(2):
                    c = top_centroid(masks[i][0])
                    if c is not None:
                        mem[i] = c
            mem_by_block.append([None if m is None else m.copy() for m in mem])
            hands.append(d._sv_hand(fr[b][:128]))
        for e in r['events']:
            if e['event'] not in ('placement', 'drop'):
                continue
            o, s1 = e['object'], e['step']
            if np.hypot(pose[s1, o, 0] - gx, pose[s1, o, 1] - gy) > .08:
                continue
            b = s1 // 5 - BACK
            if b < 1:
                continue
            st = 5 * b
            others = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[st, j, 0] - gx, pose[st, j, 1] - gy) < .06]
            if not others:
                continue
            top = max(others, key=lambda j: bounds[st, j, 1, 2])
            need = -(pose[st, o, :2] - pose[st, top, :2]) * 100
            hc, mm = hands[b], mem_by_block[b]
            if hc is None or mm[0] is None or mm[1] is None:
                continue
            v = np.concatenate([hc[:2] - mm[0], hc[2:] - mm[1]])
            rows.append((r['scene'], e['event'] == 'placement', *need, *v))
R = np.array([x[1:] for x in rows], float); ep = np.array([x[0] for x in rows])
ok, need, V = R[:, 0] == 1, R[:, 1:3], R[:, 3:7]
print(f'{len(R)} releases onto a tower measured (BACK={BACK}); needed correction median {np.median(np.linalg.norm(need, axis=1)):.1f} cm; placement rate {ok.mean():.2f}')
Xa = np.c_[V, np.ones(len(V))]; P = np.full_like(need, np.nan)
for e_ in np.unique(ep):
    tr, te = ep != e_, ep == e_
    W = np.linalg.solve(Xa[tr].T @ Xa[tr] + 1.0 * np.eye(5), Xa[tr].T @ need[tr]); P[te] = Xa[te] @ W
r2 = [1 - np.var(need[:, k] - P[:, k]) / np.var(need[:, k]) for k in range(2)]
cos = (P * need).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(need, axis=1) + 1e-9)
big = np.linalg.norm(need, axis=1) > 1.5
print(f'LOEO fit (privileged labels, ceiling): R^2 x {r2[0]:+.2f} y {r2[1]:+.2f}; cos median {np.median(cos):+.2f}; '
      f'where |needed| > 1.5 cm (n={big.sum()}): cos median {np.median(cos[big]):+.2f}, >0.5 {np.mean(cos[big] > .5):.2f}')
