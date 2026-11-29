"""Route C offline check (analysis only; privileged labels only to score): is a held tall box's tilt visible in the
images before the release at the tower? For every release of a tall box within 6 cm (xy) of the goal (events
'placement'/'drop' of a lifted box), at blocks b_rel-K: the blob of the box's colour that touches the hand (or the
largest of that colour above the tower zone) in each view; its principal-axis angle vs the same box's init-frame
blob angle (upright). tilt_img = max over views of the angle change (deg, mod 180). True tilt = angle between the
box z axis and world z. Reports Spearman, AUC for true tilt > 5 deg, and placement rate by image tilt.
usage: routeC_tilt.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boxsel import hsv, HUES, describe, init_boxes
from routeA_check import map_objects, g, SEEDS
HU = {n: (a, b) for n, a, b in HUES}


def tilt(q):
    w, x, y, z = q
    zz = 1 - 2 * (x * x + y * y)                     # world-z component of the box z axis
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))


def blob_angle(m):
    ys, xs = np.nonzero(m)
    if len(ys) < 12:
        return None
    c = np.cov(np.stack([xs, ys]).astype(float))
    ev, evec = np.linalg.eigh(c)
    if ev[1] < 1.3 * ev[0]:                          # nearly round: no reliable axis
        return None
    return np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180


def held_blob(view, colour, hand_near):
    h, s, v = hsv(view)
    lo, hi = HU[colour]
    lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (v > .35))
    best = None
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 12 or not (m & hand_near).any():
            continue
        if best is None or m.sum() > best.sum():
            best = m
    return best


rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        i = SEEDS.index(r['scene'])
        pv = np.load(r['privfile']); pose = pv['object_pose']
        fr = np.load(ff)['frames']
        init = g['init_frames'][i]
        idesc = describe(init); boxes = init_boxes(idesc)
        mp = map_objects(r, pose[0], boxes); inv = {o: k for k, o in mp.items() if o is not None}
        gx, gy = r['goal_xy']
        lifted = set()
        for e in r['events']:
            o = e['object']
            if e['event'] in ('lift', 'regrasp'):
                lifted.add(o)
                continue
            if e['event'] not in ('placement', 'drop') or o not in lifted:
                continue
            lifted.discard(o)
            t = e['step']
            if r['objects'][o]['size'][2] < .07 or np.hypot(pose[t, o, 0] - gx, pose[t, o, 1] - gy) > .06:
                continue
            if o not in inv:
                continue
            ref_ang = []
            for vi in range(2):
                v = init[:, vi * 128:(vi + 1) * 128]
                b = boxes[inv[o]]
                h, s, val = hsv(v)
                lo, hi = HU[b['c']]
                lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (val > .35))
                py, px = b['px'][vi]
                k = lab[int(round(py)), int(round(px))]
                ref_ang.append(blob_angle(lab == k) if k else None)
            for K in (0, 1, 2, 4):
                bb = t // 5 - K
                if bb < 0:
                    continue
                d = describe(fr[bb][:128])
                angs = []
                for vi in range(2):
                    near = ndimage.binary_dilation(d[vi]['hand'], iterations=2)
                    m = held_blob(fr[bb][:128, vi * 128:(vi + 1) * 128], r['objects'][o]['material'], near)
                    a = blob_angle(m) if m is not None else None
                    if a is not None and ref_ang[vi] is not None:
                        dd = abs(a - ref_ang[vi]) % 180
                        angs.append(min(dd, 180 - dd))
                if angs:
                    rows.append((K, max(angs), tilt(pose[bb * 5, o, 3:]), e['event'] == 'placement'))
R = np.array(rows, float)
rk = lambda x: np.argsort(np.argsort(x))
for K in (0, 1, 2, 4):
    S = R[R[:, 0] == K]
    if len(S) < 5:
        continue
    sp = np.corrcoef(rk(S[:, 1]), rk(S[:, 2]))[0, 1]
    pos, neg = S[S[:, 2] > 5, 1], S[S[:, 2] <= 5, 1]
    auc = (pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean() if len(pos) and len(neg) else np.nan
    q = np.median(S[:, 1])
    print(f'K={K}: n={len(S)} Spearman(img, true tilt) {sp:+.2f}; AUC(true > 5 deg) {auc:.2f} ({len(pos)} tilted); '
          f'placed when img tilt below median {S[S[:, 1] < q, 3].mean():.2f}, above {S[S[:, 1] >= q, 3].mean():.2f}; '
          f'true tilt median placed {np.median(S[S[:, 3] == 1, 2]):.1f} failed {np.median(S[S[:, 3] == 0, 2]) if (S[:, 3] == 0).any() else float("nan"):.1f}')
