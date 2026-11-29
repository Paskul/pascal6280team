"""Route 1 offline check (analysis only; privileged labels only to SCORE). Does a remembered, unoccluded box position
give the alignment DIRECTION near the grasp? Per episode saved with frames: each box's blob centroid (per view) is
remembered from the last frame where it did not touch the dilated hand mask. At each real grasp attempt (blocks
b0-K..b0), v_mem = hand centroid - remembered centroid of the box nearest the hand (4D, both views), vs the classic
v_cur = hand centroid - current blob centroid of the touching box. Leave-one-episode-out ridge fit of the needed world
correction (privileged: -(hand - box - IDEAL), cm) on [v, 1]; report R^2 and the cosine of predicted vs needed.
usage: mem_replay.py RESULTS.jsonl [RESULTS.jsonl ...]"""
import json, os, sys
import numpy as np
from scipy import ndimage
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
HUES = (('orange', 10, 45), ('blue', 195, 225), ('purple', 265, 300))
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}
BACK = int(os.environ.get('BACK', 0))


def hsv(img):
    x = img.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, gg, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, (gg - b) / d % 6, np.where(mx == gg, (b - r) / d + 2, (r - gg) / d + 4)) * 60
    return h, d / (mx + 1e-6), mx


def view_info(v):
    h, s, val = hsv(v)
    hand = (s < .18) & (val > .55)
    hl, hn = ndimage.label(hand)
    if hn:
        big = np.flatnonzero(ndimage.sum(hand, hl, np.arange(1, hn + 1)) >= 40) + 1
        hand = np.isin(hl, big)
    hc = None
    if hand.sum() >= 30:
        ys, xs = np.nonzero(hand)
        hc = np.array([ys.mean(), xs.mean()])
    near = ndimage.binary_dilation(hand, iterations=4)
    blobs = []
    for name, lo, hi in HUES:
        lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() >= 8:
                ys, xs = np.nonzero(m)
                blobs.append((name, ys.mean(), xs.mean(), bool((near & m).any())))
    return hc, blobs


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
        hand, pose = pv['hand'], pv['object_pose']
        init = np.asarray(g['init_frames'][seeds.index(r['scene'])])
        mem = []
        for vi in range(2):
            _, bl = view_info(init[:, vi * 128:(vi + 1) * 128])
            mem.append([[b[0], b[1], b[2]] for b in bl])
        per_block = []
        for b in range(len(fr)):
            f = fr[b][:128]
            snap = []
            for vi in range(2):
                hc, bl = view_info(f[:, vi * 128:(vi + 1) * 128])
                for name, cy, cx, touch in bl:
                    if touch:
                        continue
                    cand = [m for m in mem[vi] if m[0] == name]
                    if not cand:
                        continue
                    m = min(cand, key=lambda m: np.hypot(m[1] - cy, m[2] - cx))
                    if np.hypot(m[1] - cy, m[2] - cx) <= 15:
                        m[1], m[2] = cy, cx
                cur = [(name, cy, cx) for name, cy, cx, touch in bl if touch]
                snap.append((hc, [list(m) for m in mem[vi]], cur))
            per_block.append(snap)
        objs = r['objects']
        for a in attempts(r):
            if a['artifact']:
                continue
            b = a['step'] // 5 - BACK
            if b < 0 or b >= len(per_block):
                continue
            o = a['obj']; col = objs[o]['material']; tall = objs[o]['size'][2] > .07
            s0 = 5 * b
            need = -(hand[b, :2] - pose[s0, o, :2] - IDEAL[tall]) * 100
            vm, vc, ok = [], [], True
            for vi in range(2):
                hc, memv, cur = per_block[b][vi]
                if hc is None:
                    ok = False; break
                cm = [m for m in memv if m[0] == col]
                if not cm:
                    ok = False; break
                m = min(cm, key=lambda m: np.hypot(m[1] - hc[0], m[2] - hc[1]))
                vm += [hc[0] - m[1], hc[1] - m[2]]
                cc = [c for c in cur if c[0] == col]
                if cc:
                    c = min(cc, key=lambda c: np.hypot(c[1] - hc[0], c[2] - hc[1]))
                    vc += [hc[0] - c[1], hc[1] - c[2]]
                else:
                    vc += [np.nan, np.nan]
            if ok:
                rows.append((r['scene'], a['ok'], *need, *vm, *vc))
R = np.array([x[1:] for x in rows], float)
ep = np.array([x[0] for x in rows])
ok, need, VM, VC = R[:, 0] == 1, R[:, 1:3], R[:, 3:7], R[:, 7:11]
print(f'{len(R)} attempts measured (BACK={BACK} blocks before the attempt start); needed correction median {np.median(np.linalg.norm(need, axis=1)):.1f} cm')


def loeo(X, Y, mask):
    pred = np.full_like(Y, np.nan)
    Xa = np.c_[X, np.ones(len(X))]
    for e in np.unique(ep[mask]):
        tr = mask & (ep != e); te = mask & (ep == e)
        if tr.sum() < 8:
            continue
        W = np.linalg.solve(Xa[tr].T @ Xa[tr] + 1.0 * np.eye(Xa.shape[1]), Xa[tr].T @ Y[tr])
        pred[te] = Xa[te] @ W
    return pred


for name, X in (('remembered box (v_mem)', VM), ('current blob (v_cur)', VC)):
    m = np.isfinite(X).all(1)
    P = loeo(X, need, m)
    q = m & np.isfinite(P).all(1)
    r2 = [1 - np.nanvar(need[q, k] - P[q, k]) / np.var(need[q, k]) for k in range(2)]
    cos = (P[q] * need[q]).sum(1) / (np.linalg.norm(P[q], axis=1) * np.linalg.norm(need[q], axis=1) + 1e-9)
    big = np.linalg.norm(need[q], axis=1) > 1.0
    print(f'{name:24s} n={q.sum():3d}  R^2 x {r2[0]:+.2f} y {r2[1]:+.2f} | cosine median {np.median(cos):+.2f}, '
          f'cos>0.5 {np.mean(cos > .5):.2f}; where |needed| > 1 cm (n={big.sum()}): cos median {np.median(cos[big]):+.2f}, cos>0.5 {np.mean(cos[big] > .5):.2f}')
