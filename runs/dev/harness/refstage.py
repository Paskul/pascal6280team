"""Visual reference stage per subgoal (prototype): placement boundaries = largest jumps of the hand-clear
tower area along the subgoal sequence."""
import numpy as np

import tower


def ref_stages(sub_frames, init_frame, min_jump=40, max_stages=4):
    zones = tower.zone_box(init_frame)
    meas = [tower.measure(f, zones) for f in sub_frames]
    n = len(meas)
    # carry the last hand-clear area forward (occluded frames inherit the previous clean value)
    area, last = [], 0
    for a, clear in meas:
        if clear:
            last = a
        area.append(last)
    area = np.maximum.accumulate(np.array(area, float))   # the reference tower only grows
    jumps = np.diff(np.r_[0, area])
    order = [j for j in np.argsort(-jumps) if jumps[j] >= min_jump][:max_stages]
    bounds = sorted(order)
    stage = np.array([sum(b <= j for b in bounds) for j in range(n)])
    levels = [float(np.median(area[stage == k])) if (stage == k).any() else np.nan for k in range(max_stages + 1)]
    return stage, levels, zones, area


class LiveCount:
    """Live stack-size estimate: hand-clear tower area vs the reference plateau levels (midpoint
    thresholds), changed only after `persist` consecutive hand-clear calls agree."""

    def __init__(self, levels, zones, persist=3):
        lv = [0.0] + [x for x in levels[1:] if np.isfinite(x)]
        self.th = [(a + b) / 2 for a, b in zip(lv[:-1], lv[1:])]
        self.zones, self.persist = zones, persist
        self.count, self.cand, self.n = 0, 0, 0

    def update(self, frame):
        a, clear = tower.measure(frame, self.zones)
        if not clear:
            return self.count
        est = int(sum(a >= t for t in self.th))
        if est == self.cand:
            self.n += 1
        else:
            self.cand, self.n = est, 1
        if self.n >= self.persist:
            self.count = self.cand
        return self.count
