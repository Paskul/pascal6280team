"""Feasibility (analysis only): can the images measure how far the held box is off the tower top before a release?
For each release near the tower (placement, or drop within 8 cm of the goal) in episodes saved with frames: at the
last block before the release, per view, the x/y-pixel offset between the held box's blob (touching the hand, not the
tower) and the top blob of the tower (agent's own _tower_height mask). Compared with the privileged xy offset.
usage: place_pixels.py RESULTS.jsonl [BACK]"""
import json, os, sys
import numpy as np
from scipy import ndimage
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO)
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7g_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
BACK = int(sys.argv[2]) if len(sys.argv) > 2 else 1
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])


class Dummy:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _zones = A._zones


d = Dummy()


def measure(frame, zones):
    out = []
    for v, z in zip((frame[:, :128], frame[:, 128:]), zones):
        if z is None:
            return None
        y1, x0, x1, zm = z
        h, s, val = d._hsv(v)
        box = np.zeros(v.shape[:2], bool)
        for _, lo, hi in d._HUES:
            box |= (h > lo) & (h < hi) & (s > .45) & (val > .45)
        hand = (s < .18) & (val > .55)
        hl, hn = ndimage.label(hand)
        if hn:
            big = np.flatnonzero(ndimage.sum(hand, hl, np.arange(1, hn + 1)) >= 40) + 1
            hand = np.isin(hl, big)
        if hand.sum() < 30:
            return None
        lab, n = ndimage.label(box)
        if not n:
            return None
        near = ndimage.binary_dilation(hand, iterations=2)
        held = [k for k in np.unique(lab[near & (lab > 0)]) if (lab == k).sum() >= 12]
        seed = ndimage.binary_dilation(zm, iterations=2)
        base = [k for k in np.unique(lab[seed & (lab > 0)])]
        tower = [k for k in base if k not in held]
        if not held or not tower:
            return None
        hb = max(held, key=lambda k: (lab == k).sum())
        # top tower blob: grow from the zone through touching blobs (not the held one), take the highest
        keep = set(tower)
        while True:
            m = np.isin(lab, list(keep))
            nb = set(np.unique(lab[ndimage.binary_dilation(m, iterations=1) & (lab > 0)])) - {hb}
            if nb <= keep:
                break
            keep |= nb
        top = min(keep, key=lambda k: np.nonzero(lab == k)[0].min())
        hy, hx = np.nonzero(lab == hb)
        ty, tx = np.nonzero(lab == top)
        out += [hx.mean() - tx.mean(), hy.max() - ty.min()]
    return np.array(out)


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
    pose, bounds = pv['object_pose'], pv['object_bounds']
    zones = d._zones(np.asarray(g['init_frames'][seeds.index(r['scene'])]))
    gx, gy = r['goal_xy']
    for e in r['events']:
        if e['event'] not in ('placement', 'drop'):
            continue
        o, s1 = e['object'], e['step']
        xy = pose[s1, o, :2]
        if np.hypot(xy[0] - gx, xy[1] - gy) > .08:
            continue
        b = s1 // 5 - BACK
        if b < 1 or b >= len(fr):
            continue
        st = b * 5
        others = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[st, j, 0] - gx, pose[st, j, 1] - gy) < .06]
        if not others:
            continue
        top = max(others, key=lambda j: bounds[st, j, 1, 2])
        off = (pose[st, o, :2] - pose[st, top, :2]) * 100
        m = measure(fr[b][:128], zones)
        if m is None:
            rows.append((e['event'] == 'placement', *off, *[np.nan] * 4))
        else:
            rows.append((e['event'] == 'placement', *off, *m))
R = np.array(rows, float)
ok = ~np.isnan(R[:, 3])
print(f'{len(R)} releases near the tower, measured in both views: {ok.sum()}; placement rate {R[:, 0].mean():.2f}')
M = R[ok]
off = np.hypot(M[:, 1], M[:, 2])
X = np.c_[M[:, 3], M[:, 5], np.ones(len(M))]
for j, nm in ((1, 'x'), (2, 'y')):
    c, *_ = np.linalg.lstsq(X, M[:, j], rcond=None)
    pred = X @ c
    print(f'privileged offset {nm} (cm) ~ view1 dx, view2 dx: R^2 {1 - np.var(M[:, j] - pred) / np.var(M[:, j]):.2f}, coef {np.round(c, 3)}')
pix = np.hypot(M[:, 3], M[:, 5])
print(f'|dx| (px, both views) placements median {np.median(pix[M[:, 0] == 1]):.1f}, failures {np.median(pix[M[:, 0] == 0]):.1f}; '
      f'Spearman(|dx|, true offset) {np.corrcoef(np.argsort(np.argsort(pix)), np.argsort(np.argsort(off)))[0, 1]:+.2f}')
print('vertical gap px (view1, view2) median:', np.round(np.median(M[:, [4, 6]], 0), 1))
