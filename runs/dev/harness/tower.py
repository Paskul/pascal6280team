"""Image-only tower measure (prototype). Zone = green square found in the episode's first frame.
Tower pixels = box-coloured blobs connected (through other such blobs) to the dilated zone region and
lying above the zone's bottom edge. Returns per view: tower area (px) and top (min y).
"""
import numpy as np
from scipy import ndimage

import vis


def zone_box(frame):
    """Per view: zone mask bbox (y0, y1, x0, x1) from an (empty-zone) frame, or None."""
    out = []
    for v in (frame[:, :128], frame[:, 128:]):
        h, s, val = vis.hsv(v)
        z = (h > 140) & (h < 175) & (s > .3) & (val > .3)
        lab, n = ndimage.label(z)
        if not n:
            out.append(None)
            continue
        sizes = ndimage.sum(z, lab, np.arange(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
        ys, xs = np.nonzero(m)
        out.append((ys.min(), ys.max(), xs.min(), xs.max(), m))
    return out


def tower(frame, zones, hand_exclude=True):
    out = []
    for v, z in zip((frame[:, :128], frame[:, 128:]), zones):
        if z is None:
            out.append((0, np.nan))
            continue
        y0, y1, x0, x1, zm = z
        h, s, val = vis.hsv(v)
        box = np.zeros(v.shape[:2], bool)
        for _, lo, hi in vis.HUES:
            box |= (h > lo) & (h < hi) & (s > .45) & (val > .45)
        col = np.zeros_like(box)
        col[:y1 + 1, max(0, x0 - 3):x1 + 4] = True
        cand = box & col
        lab, n = ndimage.label(cand)
        if not n:
            out.append((0, np.nan))
            continue
        seed = ndimage.binary_dilation(zm, iterations=2)
        keep = np.zeros(n + 1, bool)
        for k in range(1, n + 1):
            if (seed & (lab == k)).any():
                keep[k] = True
        # grow through touching blobs (stacked boxes)
        changed = True
        while changed:
            changed = False
            cur = keep[lab] & (lab > 0)
            near = ndimage.binary_dilation(cur, iterations=1)
            for k in range(1, n + 1):
                if not keep[k] and (near & (lab == k)).any():
                    keep[k] = changed = True
        t = keep[lab] & (lab > 0)
        ys, _ = np.nonzero(t)
        out.append((int(t.sum()), float(ys.min()) if len(ys) else np.nan))
    return out


def tower_mask(frame, zones):
    """Per view: boolean mask of tower pixels (same rule as tower())."""
    out = []
    for v, z in zip((frame[:, :128], frame[:, 128:]), zones):
        if z is None:
            out.append(np.zeros(v.shape[:2], bool))
            continue
        y0, y1, x0, x1, zm = z
        h, s, val = vis.hsv(v)
        box = np.zeros(v.shape[:2], bool)
        for _, lo, hi in vis.HUES:
            box |= (h > lo) & (h < hi) & (s > .45) & (val > .45)
        col = np.zeros_like(box)
        col[:y1 + 1, max(0, x0 - 3):x1 + 4] = True
        lab, n = ndimage.label(box & col)
        keep = np.zeros(n + 1, bool)
        seed = ndimage.binary_dilation(zm, iterations=2)
        for k in range(1, n + 1):
            keep[k] = (seed & (lab == k)).any()
        changed = True
        while changed:
            changed = False
            near = ndimage.binary_dilation(keep[lab] & (lab > 0), iterations=1)
            for k in range(1, n + 1):
                if not keep[k] and (near & (lab == k)).any():
                    keep[k] = changed = True
        out.append(keep[lab] & (lab > 0))
    return out


def measure(frame, zones):
    """(area F+S, hand_clear): hand_clear = the hand doesn't touch the dilated tower in either view."""
    tm = tower_mask(frame, zones)
    d = vis.describe(frame)
    clear = True
    for m, v in zip(tm, d):
        if m.any() and v['hand_px'] >= 20:
            if (ndimage.binary_dilation(m, iterations=3) & v['hand']).any():
                clear = False
    return int(sum(m.sum() for m in tm)), clear
