"""Image-only box identity for route A/B (prototype, analysis; ported into a cell once validated).

Boxes start on a 2 x 2 grid of slots (x ~ -0.34 / -0.17, y ~ +-0.15 m; tower at (0.16, 0)). Every box is found in the
init frame (saturated colour blobs, both views) and triangulated with the fixed camera model (cam.py), so a box is a
slot with a colour. A box is 'at its start' while a same-colour blob sits on its init blob in a view; the hand may hide
it ('occluded'). The reference's box of each stage = the box whose start position empties for good during that stage
of the subgoal sequence. Hand position = triangulated centroid of the big white blobs."""
import numpy as np
from scipy import ndimage

from cam import triangulate, project

HUES = (('orange', 10, 45), ('blue', 195, 225), ('purple', 265, 300))


def hsv(img):
    x = img.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
    return np.where(d > 0, h, 0), s, mx


def view_desc(v, min_area=8):
    h, s, val = hsv(v)
    hand = (s < .18) & (val > .55)
    hl, hn = ndimage.label(hand)
    if hn:
        big = np.flatnonzero(ndimage.sum(hand, hl, np.arange(1, hn + 1)) >= 40) + 1
        hand = np.isin(hl, big)
    blobs = []
    for name, lo, hi in HUES:
        m = (h > lo) & (h < hi) & (s > .45) & (val > .35)
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            bm = lab == k
            a = int(bm.sum())
            if a >= min_area:
                ys, xs = np.nonzero(bm)
                blobs.append(dict(c=name, y=float(ys.mean()), x=float(xs.mean()), a=a, m=bm))
    hc = None
    if hand.sum() >= 30:
        ys, xs = np.nonzero(hand)
        hc = (float(ys.mean()), float(xs.mean()))
    return dict(hand=hand, hc=hc, blobs=blobs)


def describe(frame):
    return [view_desc(frame[:, :128]), view_desc(frame[:, 128:])]


def hand_xyz(desc):
    if desc[0]['hc'] is None or desc[1]['hc'] is None:
        return None
    p, gap = triangulate(desc[0]['hc'], desc[1]['hc'])
    return p if gap < .03 else None


def init_boxes(desc):
    """Boxes from the init-frame description: for each colour, the cross-view pairing of its blobs with the smallest
    total ray gap among pairings whose triangulated centres rest on the table (z 0.01..0.07 m)."""
    import itertools
    out = []
    for name, _, _ in HUES:
        F = [b for b in desc[0]['blobs'] if b['c'] == name and b['a'] >= 15]
        S = [b for b in desc[1]['blobs'] if b['c'] == name and b['a'] >= 15]
        best = None
        k = min(len(F), len(S))
        for perm in itertools.permutations(range(len(S)), k):
            tot, pts, ok = 0.0, [], True
            for i, j in zip(range(k), perm):
                p, gap = triangulate((F[i]['y'], F[i]['x']), (S[j]['y'], S[j]['x']))
                ok &= gap < .04 and .01 < p[2] < .07
                tot += gap
                pts.append((i, j, p))
            if ok and (best is None or tot < best[0]):
                best = (tot, pts)
        for i, j, p in (best[1] if best else []):
            out.append(dict(c=name, px=[(F[i]['y'], F[i]['x']), (S[j]['y'], S[j]['x'])], xyz=p,
                            hw=[_hw(F[i]['m']), _hw(S[j]['m'])], area=[F[i]['a'], S[j]['a']]))
    return out


def _hw(m):
    ys, xs = np.nonzero(m)
    return (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)


def at_start(desc, box, tol=4.0):
    """Per view: 1 = a same-colour blob that does not touch the hand sits on the box's init position, 2 = one that
    touches the hand (this box being grasped, or another box carried over the spot), None = hidden by the hand,
    0 = empty."""
    out = []
    for vi in range(2):
        py, px = box['px'][vi]
        near = desc[vi].get('near')
        if near is None:
            near = desc[vi]['near'] = ndimage.binary_dilation(desc[vi]['hand'], iterations=2)
        code = 0
        for b in desc[vi]['blobs']:
            if b['c'] == box['c'] and np.hypot(b['y'] - py, b['x'] - px) <= tol:
                code = 2 if (b['m'] & near).any() else 1
                if code == 1:
                    break
        if code:
            out.append(code)
            continue
        hand = desc[vi]['hand']
        y0, x0 = int(round(py)), int(round(px))
        win = hand[max(0, y0 - 3):y0 + 4, max(0, x0 - 3):x0 + 4]
        out.append(None if win.any() else 0)
    return out


def fresh_live(v):
    """Live-frame reading of at_start(): the box may still be at its start (seen there, touched or not, or hidden)."""
    return 1 in v or 2 in v or v == [None, None]


def ref_pickups(sub_frames, init_desc, boxes):
    """Subgoal index after which each box's start position is empty for good (both views agree or the other view
    is hidden), or None if it never empties."""
    st = [[at_start(describe(f), b) for b in boxes] for f in sub_frames]
    out = []
    for k in range(len(boxes)):
        last = -1
        for j, s in enumerate(st):
            v = s[k]
            here = (1 in v) or (v == [None, None])
            if here:
                last = j
        out.append(last + 1 if last + 1 < len(sub_frames) else None)
    return out


def pickup_stages(pk):
    """Stage of each box = rank of its pickup subgoal (each reference stage picks exactly one box); None if never."""
    order = sorted((j, k) for k, j in enumerate(pk) if j is not None)
    st = [None] * len(pk)
    for rank, (_, k) in enumerate(order):
        st[k] = rank
    return st
