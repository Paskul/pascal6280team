"""At the moment the policy starts closing on a box (first executed block with closing amount > 1 while a box blob
touches the hand, before a real attempt), the image misalignment (min over touching colours of |hand-box vector -
colour reference|, px) vs the attempt's outcome (analysis only). usage: close_mis.py RESULTS.jsonl"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7h_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _al_touching = A._al_touching
    _al_init = A._al_init


rows = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    act = pv['actions']
    i = seeds.index(r['scene']); n = int(g['sub_count'][i])
    d = D(); d.vgoals = [np.asarray(f) for f in g['sub_frames'][i, :n]]; d.vinit_frame = np.asarray(g['init_frames'][i])
    d._al_init()
    fc = (np.clip(act[:, :, 3:], -1, 1) @ A._SQ_U).sum(1)
    for a in attempts(r):
        if a['artifact']:
            continue
        b0 = a['step'] // 5
        # the closing onset: first block in [b0-8, b0] with fc > 1 (scan backwards to the start of the closing run)
        cand = [b for b in range(max(0, b0 - 8), min(b0 + 1, len(fc))) if fc[b] > 1]
        if not cand:
            continue
        b = cand[0]
        while b - 1 >= 0 and fc[b - 1] > 1:
            b -= 1
        live = d._al_touching(fr[b][:128])
        mis = [float(np.linalg.norm(v[[0, 1, 4, 5]] - d.al_ideal[c])) for c, v in live.items() if c in d.al_ideal]
        live0 = d._al_touching(fr[min(b0, len(fr) - 1)][:128])
        mis0 = [float(np.linalg.norm(v[[0, 1, 4, 5]] - d.al_ideal[c])) for c, v in live0.items() if c in d.al_ideal]
        rows.append((a['ok'], min(mis) if mis else np.nan, min(mis0) if mis0 else np.nan, b0 - b))
R = np.array(rows, float); ok = R[:, 0] == 1
print(f'{len(R)} attempts with a closing onset; measured at onset {np.isfinite(R[:, 1]).sum()}, at attempt start {np.isfinite(R[:, 2]).sum()}; onset leads the attempt by median {np.median(R[:, 3]):.0f} blocks')
for j, nm in ((1, 'closing onset'), (2, 'attempt start')):
    m = np.isfinite(R[:, j]); x = R[m, j]; y = ok[m]

    print(f'{nm:14s}: ok median {np.median(x[y]):.1f} px, fail median {np.median(x[~y]):.1f} px; ' +
          '; '.join(f'>{t} px: {int((x > t).sum())} attempts, success {y[x > t].mean():.2f} (below: {y[x <= t].mean():.2f})' for t in (8, 10, 12)))
