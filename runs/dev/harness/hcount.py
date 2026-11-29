"""Visual stack count from tower height (prototype)."""
import numpy as np
from scipy import ndimage

import tower
import vis

REF_MM = [0, 55, 110, 195, 280]                         # scripted reference: short boxes first
FEAS = [[0], [55, 85], [110, 140, 170], [195, 225], [280]]


def height(frame, zones):
    """Sum over views of (zone bottom y - top y of tower pixels); hand_clear flag."""
    tm = tower.tower_mask(frame, zones)
    d = vis.describe(frame)
    tot, clear = 0., True
    for m, v, z in zip(tm, d, zones):
        if z is None or not m.any():
            continue
        ys, _ = np.nonzero(m)
        tot += float(z[1] - ys.min())
        if v['hand_px'] >= 20 and (ndimage.binary_dilation(m, iterations=3) & v['hand']).any():
            clear = False
    return tot, clear


def ref_profile(sub_frames, init_frame):
    zones = tower.zone_box(init_frame)
    h, last = [], 0.
    for f in sub_frames:
        x, clear = height(f, zones)
        if clear:
            last = x
        h.append(last)
    h = np.maximum.accumulate(np.array(h))
    # stage = number of sustained steps >= 6 px (sum of views)
    stage, cur, base = [], 0, 0.
    for x in h:
        if x >= base + 6 and cur < 4:
            cur, base = cur + 1, x
        stage.append(cur)
    stage = np.array(stage)
    lv = {k: float(np.median(h[stage == k])) for k in range(1, 5) if (stage == k).any()}
    num = sum(lv[k] * REF_MM[k] for k in lv)
    den = sum(REF_MM[k] ** 2 for k in lv)
    scale = num / den if den else np.nan                 # px (sum of views) per mm
    return stage, scale, zones


def count_from_height(h, scale):
    mm = h / scale
    return int(np.argmin([min(abs(mm - f) for f in F) for F in FEAS]))


# Fixed camera geometry (calibrated on val scenes 1-100, not used for testing): tower height summed over
# the two views ~= A + B * mm.
A, B = 20.4, 0.229
FEAS_PX = [[0.]] + [[A + B * mm for mm in F] for F in FEAS[1:]]
REF_PX = [0.] + [A + B * mm for mm in REF_MM[1:]]


def count_px(h, feas=FEAS_PX):
    return int(np.argmin([min(abs(h - f) for f in F) for F in feas]))


def ref_stage_px(sub_frames, init_frame):
    zones = tower.zone_box(init_frame)
    h, last = [], 0.
    for f in sub_frames:
        x, clear = height(f, zones)
        if clear:
            last = x
        h.append(last)
    h = np.maximum.accumulate(np.array(h))
    return np.array([count_px(x, [[v] for v in REF_PX]) for x in h]), zones
