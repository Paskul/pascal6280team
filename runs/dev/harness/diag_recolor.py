#!/usr/bin/env python
"""Idea 51 prerequisite: how much does the frozen encoder's latent move when two boxes' colors are
swapped in a subgoal image (same geometry, same hand), compared with the gap between consecutive
subgoals (the planner's switching scale) and with the threshold tau*gap?"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
sys.path.insert(0, str(REPO))
os.chdir(REPO)
import torch  # noqa: E402
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb  # noqa: E402

DEV = REPO/'runs/dev'
ns = {'__name__': 'cell7'}
exec(compile((DEV/'cells/final_A.py').read_text(), 'cell7', 'exec'), ns)
agent = ns['GoalPlanningAgent'](str(DEV/'ckpt/df-smwm-c1-sigma04.pt'), 'cuda', candidates=16, generate=16,
                                execute=1, tau=0.25)
g = np.load(REPO/'dataset/goals/scripted-val300-every80/goals.npz')

# hue windows (degrees) for the three box materials and the goal zone (from the course materials' RGB)
HUE = dict(orange=(10, 45), blue=(195, 225), purple=(265, 300))


def masks(img):
    hsv = rgb_to_hsv(img.astype(np.float32)/255)
    h, s, v = hsv[..., 0]*360, hsv[..., 1], hsv[..., 2]
    return {k: (h > lo) & (h < hi) & (s > .45) & (v > .45) for k, (lo, hi) in HUE.items()}, hsv


def swap(img, a, b):
    """Exchange the hues of material a and b (keep saturation/value -> shading preserved)."""
    m, hsv = masks(img)
    out = hsv.copy()
    ha = np.mean(HUE[a])/360
    hb = np.mean(HUE[b])/360
    out[..., 0][m[a]] = (hsv[..., 0][m[a]] - ha + hb) % 1
    out[..., 0][m[b]] = (hsv[..., 0][m[b]] - hb + ha) % 1
    return (hsv_to_rgb(out)*255).round().clip(0, 255).astype(np.uint8), m[a].sum() + m[b].sum()


rows = []
rng = np.random.default_rng(0)
for i in rng.choice(100, 40, replace=False):
    n = int(g['sub_count'][i])
    fr = g['sub_frames'][i, :n]
    z = agent._encode(fr)
    init = agent._encode(g['init_frames'][i][None])
    gap = (z - torch.cat([init, z[:-1]])).square().sum(-1)
    for j in rng.choice(n, 3, replace=False):
        for a, b in (('orange', 'blue'), ('orange', 'purple'), ('blue', 'purple')):
            sw, px = swap(fr[j], a, b)
            if px < 30:
                continue
            zs = agent._encode(sw[None])[0]
            # control: re-encode an image with a tiny change (one intensity level on 1% of pixels)
            d = float((zs - z[j]).square().sum())
            rows.append((d, float(gap[j]), float(gap.median()), px))
r = np.array(rows)
print(f'{len(r)} swaps; latent change ||z_swap - z||^2: median {np.median(r[:, 0]):.2f} '
      f'(p10 {np.percentile(r[:, 0], 10):.2f}, p90 {np.percentile(r[:, 0], 90):.2f})')
print(f'gap of that subgoal: median {np.median(r[:, 1]):.2f}; ratio swap/gap: median {np.median(r[:, 0]/r[:, 1]):.3f}, '
      f'p90 {np.percentile(r[:, 0]/r[:, 1], 90):.3f}; colored pixels swapped: median {np.median(r[:, 3]):.0f}')
