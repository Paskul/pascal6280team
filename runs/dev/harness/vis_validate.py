#!/usr/bin/env python
"""Validate vis.held() against privileged labels on episodes saved with --frame-scenes.

usage: vis_validate.py PRIVDIR [PRIVDIR ...]
Label at block k (frame rendered at step 5k): 'lifted' = some object airborne in hand contact
(signals.row_lifted), 'contact' = some object touched by the hand.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
import vis  # noqa: E402
from assignment.training.data.signals import row_lifted  # noqa: E402

tp = fp = fn = tn = 0
per_view = np.zeros((2, 2, 2))   # view, label, pred
for d in sys.argv[1:]:
    for fpath in sorted(Path(d).glob('*.frames.npz')):
        frames = np.load(fpath)['frames']
        pv = np.load(str(fpath).replace('.frames.npz', '.npz'))
        init = vis.describe(frames[0])
        for k, f in enumerate(frames):
            t = min(5 * k, len(pv['object_bounds']) - 1)
            row = {key: pv[key][t] for key in pv.files if key.startswith('object_')}
            lab = bool(row_lifted(row).any())
            hv = vis.held(vis.describe(f), init)
            pred = any(hv)
            tp += lab and pred
            fp += (not lab) and pred
            fn += lab and not pred
            tn += (not lab) and not pred
            for v in range(2):
                per_view[v, int(lab), int(hv[v])] += 1
        print(fpath.name, f'blocks {len(frames)}')
print(f'held (either view) vs lifted: TP {tp} FP {fp} FN {fn} TN {tn}; recall {tp / max(1, tp + fn):.2f}, '
      f'precision {tp / max(1, tp + fp):.2f}')
for v in range(2):
    m = per_view[v]
    print(f'  view {v}: recall {m[1, 1] / max(1, m[1].sum()):.2f}, false-pos rate {m[0, 1] / max(1, m[0].sum()):.3f}')
