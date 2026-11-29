"""Feasibility check: can the camera images measure grasp misalignment? On episodes saved with frames, at each real
grasp attempt start: in both views, the vector from the target box's colour blob centroid to the hand mask centroid
(pixels). Its deviation from the median vector of successful attempts is compared with the privileged xy misalignment.
Analysis only (uses privileged labels to pick the attempted box and to score the measurement).
usage: align_pixels.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts

HUES = {'orange': (10, 45), 'blue': (195, 225), 'purple': (265, 300)}
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}


def hsv(img):
    x = img.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, d / (mx + 1e-6), mx


def feats(view, colour):
    h, s, v = hsv(view)
    hand = (s < .18) & (v > .55)
    if hand.sum() < 30:
        return None
    lo, hi = HUES[colour]
    box = (h > lo) & (h < hi) & (s > .45) & (v > .35)
    lab, n = ndimage.label(box)
    if n == 0:
        return None
    hy, hx = np.nonzero(hand)
    hc = np.array([hy.mean(), hx.mean()])
    near = ndimage.binary_dilation(hand, iterations=6)
    best, bd = None, 1e9
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 8:
            continue
        ys, xs = np.nonzero(m)
        c = np.array([ys.mean(), xs.mean()])
        d = np.linalg.norm(c - hc) - (50 if (near & m).any() else 0)
        if d < bd:
            best, bd = c, d
    if best is None:
        return None
    return hc - best


rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        pf = r['privfile']
        ff = pf.replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        pv, fr = np.load(pf), np.load(ff)['frames']
        for a in attempts(r):
            if a['artifact']:
                continue
            o, s0 = a['obj'], a['step']
            b = min(s0 // 5, len(fr) - 1)
            img = fr[b][:128]
            colour = r['objects'][o]['material']
            f1, f2 = feats(img[:, :128], colour), feats(img[:, 128:], colour)
            if f1 is None or f2 is None:
                continue
            tall = r['objects'][o]['size'][2] > .07
            dev = float(np.linalg.norm(pv['hand'][b, :2] - pv['object_pose'][s0, o, :2] - IDEAL[tall]))
            rows.append((a['ok'], tall, dev, *f1, *f2))
R = np.array(rows, dtype=float)
ok = R[:, 0] == 1
print(f'{len(R)} attempts with both blobs found, success {ok.mean():.2f}')
F = R[:, 3:]
ideal = np.median(F[ok], 0)
pix = np.linalg.norm(F - ideal, axis=1)
print('median successful hand-minus-box vector (px, view1 y,x / view2 y,x):', np.round(ideal, 1))
print(f'pixel deviation: ok median {np.median(pix[ok]):.1f} px, fail {np.median(pix[~ok]):.1f} px')
print(f'corr(pixel deviation, true misalignment) = {np.corrcoef(pix, R[:, 2])[0, 1]:+.2f}; '
      f'Spearman = {np.corrcoef(np.argsort(np.argsort(pix)), np.argsort(np.argsort(R[:, 2])))[0, 1]:+.2f}')
q = np.median(pix)
print(f'success when pixel deviation below median {ok[pix < q].mean():.2f}, above {ok[pix >= q].mean():.2f}')
