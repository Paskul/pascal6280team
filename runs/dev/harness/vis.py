"""Image-only perception for the planner (prototype; ported into the cell-7 class once validated).

Each frame is (128, 256, 3) uint8 = [front | side], 128x128 each. HSV thresholds:
  hand   : low saturation, bright (white/grey hand)
  boxes  : saturated orange / blue / purple blobs (the three fixed box materials)
A box is 'held' in a view if one of its blobs touches the (dilated) hand mask and has moved away from
every same-colour blob position in the episode's first frame. held(frame) = held in either view.
"""
import numpy as np
from scipy import ndimage

HUES = (('orange', 10, 45), ('blue', 195, 225), ('purple', 265, 300))
DILATE = np.ones((5, 5), bool)


def hsv(img):
    x = img.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
    h = np.where(d > 0, h, 0)
    return h, s, mx


def view_desc(v):
    h, s, val = hsv(v)
    hand = (s < .18) & (val > .55)
    blobs = []
    for name, lo, hi in HUES:
        m = (h > lo) & (h < hi) & (s > .45) & (val > .45)
        lab, n = ndimage.label(m)
        if not n:
            continue
        idx = np.arange(1, n + 1)
        area = ndimage.sum(m, lab, idx)
        cy, cx = np.array(ndimage.center_of_mass(m, lab, idx)).T if n else ([], [])
        for k in range(n):
            if area[k] >= 6:
                blobs.append(dict(color=name, area=float(area[k]), y=float(cy[k]), x=float(cx[k]),
                                  mask=(lab == k + 1)))
    ys, xs = np.nonzero(hand)
    return dict(hand=hand, hand_px=int(hand.sum()),
                hand_y=float(ys.mean()) if len(ys) else np.nan, hand_x=float(xs.mean()) if len(xs) else np.nan,
                hand_bottom=float(ys.max()) if len(ys) else np.nan, blobs=blobs)


def describe(img):
    return [view_desc(img[:, :128]), view_desc(img[:, 128:])]


def held(desc, init_desc, move_px=4.0):
    """Per view: is some box blob touching the hand and displaced from its first-frame position?"""
    out = []
    for d, d0 in zip(desc, init_desc):
        if d['hand_px'] < 20:
            out.append(False)
            continue
        near = ndimage.binary_dilation(d['hand'], DILATE)
        hit = False
        for b in d['blobs']:
            if not (b['mask'] & near).any():
                continue
            same = [c for c in d0['blobs'] if c['color'] == b['color']]
            moved = min((np.hypot(b['y'] - c['y'], b['x'] - c['x']) for c in same), default=99.) > move_px
            if moved:
                hit = True
                break
        out.append(hit)
    return out
