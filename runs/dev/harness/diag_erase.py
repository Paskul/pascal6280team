#!/usr/bin/env python
"""Can the latent tell a box in the hand from an empty hand? For reference subgoal frames in which a
box blob touches the hand and has left its start position (= carried box), erase that blob (fill each
pixel with the median colour of non-box, non-hand pixels in a ring around it) and measure the latent
change, relative to the subgoal gap. Compare with erasing a resting box elsewhere in the same frame."""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO/'runs/dev/harness'))
os.chdir(REPO)
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402
import vis  # noqa: E402

DEV = REPO/'runs/dev'
ns = {'__name__': 'cell7'}
exec(compile((DEV/'cells/final_A.py').read_text(), 'cell7', 'exec'), ns)
agent = ns['GoalPlanningAgent'](str(DEV/'ckpt/df-smwm-c1-sigma04.pt'), 'cuda', candidates=16, generate=16,
                                execute=1, tau=0.25)
g = np.load(REPO/'dataset/goals/scripted-val300-every80/goals.npz')


def erase(img, view, mask):
    out = img.copy()
    v = out[:, :128] if view == 0 else out[:, 128:]
    ring = ndimage.binary_dilation(mask, iterations=4) & ~ndimage.binary_dilation(mask, iterations=1)
    d = vis.view_desc(v)
    keep = ring & ~d['hand']
    for b in d['blobs']:
        keep &= ~b['mask']
    if keep.sum() < 5:
        return None
    fill = np.median(v[keep], axis=0)
    v[ndimage.binary_dilation(mask, iterations=1)] = fill
    return out


res = []
for i in range(100, 140):
    n = int(g['sub_count'][i])
    fr = g['sub_frames'][i, :n]
    init = vis.describe(g['init_frames'][i])
    z = agent._encode(fr)
    gap = (z - torch.cat([agent._encode(g['init_frames'][i][None]), z[:-1]])).square().sum(-1)
    for j in range(n):
        dsc = vis.describe(fr[j])
        for view in (0, 1):
            dv, d0 = dsc[view], init[view]
            near = ndimage.binary_dilation(dv['hand'], np.ones((5, 5), bool))
            carried = [b for b in dv['blobs'] if (b['mask'] & near).any() and
                       min((np.hypot(b['y'] - c['y'], b['x'] - c['x']) for c in d0['blobs'] if c['color'] == b['color']),
                           default=99) > 6]
            resting = [b for b in dv['blobs'] if not (b['mask'] & near).any() and
                       min((np.hypot(b['y'] - c['y'], b['x'] - c['x']) for c in d0['blobs'] if c['color'] == b['color']),
                           default=99) <= 2]
            for kind, lst in (('carried', carried[:1]), ('resting', resting[:1])):
                for b in lst:
                    e = erase(fr[j], view, b['mask'])
                    if e is None:
                        continue
                    ze = agent._encode(e[None])[0]
                    res.append((kind, float((ze - z[j]).square().sum() / gap[j]), b['area']))
for kind in ('carried', 'resting'):
    r = np.array([x[1] for x in res if x[0] == kind])
    a = np.array([x[2] for x in res if x[0] == kind])
    print(f'{kind:8s} box erased in one view: n={len(r)}, latent change / subgoal gap: median {np.median(r):.3f}, '
          f'p90 {np.percentile(r, 90):.3f}; blob area median {np.median(a):.0f} px')
