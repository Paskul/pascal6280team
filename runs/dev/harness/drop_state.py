#!/usr/bin/env python
"""Where do boxes end up after a failed release / drop, and could they be picked up again? (analysis only)
For each 'drop' event (released or slipped box that did not join the structure): the box's state 40 steps later
(upright = tilt < 5 deg; yaw change mod 90; xy distance from the goal; distance from the other boxes),
steps left in the episode, and whether the episode ended below 4 boxes with this box never placed.
Usage: drop_state.py RUN.jsonl ..."""
import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV / 'harness'))
from taxonomy import load
from release_diag import tilt_deg


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


rows = []
for p in sys.argv[1:]:
    for r in load(p):
        pv = np.load(r['privfile'] if Path(r['privfile']).is_absolute() else DEV / r['privfile'])
        pose = pv['object_pose']
        T = len(pose)
        gx, gy = r['goal_xy']
        ev = r['events']
        placed_objs = {e['object'] for e in ev if e['event'] == 'placement'}
        for e in ev:
            if e['event'] != 'drop':
                continue
            t, o = e['step'], e['object']
            s = min(T - 1, t + 40)
            tl = tilt_deg(pose[s, o, 3:])
            dyaw = abs((yaw(pose[s, o, 3:]) - yaw(pose[0, o, 3:]) + 45) % 90 - 45)
            d_goal = float(np.hypot(pose[s, o, 0] - gx, pose[s, o, 1] - gy))
            others = [float(np.hypot(*(pose[s, o, :2] - pose[s, j, :2]))) for j in range(pose.shape[1]) if j != o]
            later = [x for x in ev if x['step'] > t and x['object'] == o]
            rows.append(dict(scene=r['scene'], o=o, tall=r['objects'][o]['size'][2] > .07, t=t, left=r['steps'] - t,
                             upright=tl < 5, tilt=tl, dyaw=dyaw, d_goal=d_goal, near=min(others),
                             z=float(pose[s, o, 2]), later=Counter(x['event'] for x in later),
                             placed_later=any(x['event'] == 'placement' for x in later),
                             ep_placed=r['placed'], ep_final_box=(o not in placed_objs)))
n = len(rows)
print(f'{n} drops')
up = [x for x in rows if x['upright']]
print(f'upright after 40 steps: {len(up)} ({len(up)/n:.2f}); of those yaw<5: {sum(x["dyaw"] < 5 for x in up)}; on the table (z<half+1cm) ')
good = [x for x in up if x['dyaw'] < 5 and x['near'] > 0.07 and x['d_goal'] > 0.07]
print(f'upright, yaw<5, >7 cm from the tower and from other boxes: {len(good)}; tall {sum(x["tall"] for x in good)}')
print('  their steps left: q25/50/75', np.percentile([x['left'] for x in good], [25, 50, 75]) if good else '-')
print('  later events on that box:', sum((x['later'] for x in good), Counter()))
print('  placed later anyway:', sum(x['placed_later'] for x in good), '; never placed and episode < 4:', sum((not x['placed_later']) and x['ep_placed'] < 4 for x in good))
print('d_goal of upright drops (cm) q25/50/75:', np.percentile([100*x['d_goal'] for x in up], [25, 50, 75]).round(1) if up else '-')
print('tilt of non-upright (deg) q25/50/75:', np.percentile([x['tilt'] for x in rows if not x['upright']], [25, 50, 75]).round(0))
print('yaw change of upright (deg) q25/50/75:', np.percentile([x['dyaw'] for x in up], [25, 50, 75]).round(1) if up else '-')
ep_lost = [x for x in rows if (not x['placed_later']) and x['ep_placed'] < 4]
print(f'drops never placed later in episodes ending < 4: {len(ep_lost)}; upright {sum(x["upright"] for x in ep_lost)}, upright+yaw<5 {sum(x["upright"] and x["dyaw"] < 5 for x in ep_lost)}, + clear of tower/boxes {sum(x["upright"] and x["dyaw"] < 5 and x["near"] > .07 and x["d_goal"] > .07 for x in ep_lost)}')
