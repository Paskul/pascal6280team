"""Replay the first_short trigger (cells/r7k_dev.py) on episodes saved with frames (analysis only): at closing onsets
before the first placement, the rule's tall/short call for the box touching the hand vs the attempted box's true
height. usage: fs_replay.py RESULTS.jsonl"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7k_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _fs_blobs = A._fs_blobs


d = D()
tab = {}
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
    init = np.asarray(g['init_frames'][seeds.index(r['scene'])])
    fsi = [d._fs_blobs(init[:, :128]), d._fs_blobs(init[:, 128:])]
    fc = (np.clip(act[:, :, 3:], -1, 1) @ A._SQ_U).sum(1)
    pl = [e['step'] for e in r['events'] if e['event'] == 'placement']
    t_first = min(pl) if pl else 10 ** 9
    att = [a for a in attempts(r) if not a['artifact']]
    for b in range(1, min(len(fc), len(fr))):
        if not (fc[b] > 1 and fc[b - 1] <= 1) or 5 * b >= t_first:
            continue
        hws = []
        f = fr[b][:128]
        for i, v in enumerate((f[:, :128], f[:, 128:])):
            hc, near, blobs = A._al_view(d, v)
            if hc is None:
                continue
            touch = [x for x in blobs if (near & x[3]).any()]
            if not touch:
                continue
            x = min(touch, key=lambda x: np.hypot(hc[0] - x[1], hc[1] - x[2]))
            ini = [y for y in fsi[i] if y[0] == x[0] and np.hypot(y[1] - x[1], y[2] - x[2]) <= 10]
            if ini:
                hws.append(min(ini, key=lambda y: np.hypot(y[1] - x[1], y[2] - x[2]))[3])
        nxt = [a for a in att if 0 <= a['step'] // 5 - b <= 4]
        truth = ('tall' if r['objects'][nxt[0]['obj']]['size'][2] > .07 else 'short') if nxt else 'no attempt'
        call = 'unmeasured' if not hws else ('TALL' if np.mean(hws) > 1.2 else 'short')
        tab[(truth, call)] = tab.get((truth, call), 0) + 1
for k in sorted(tab):
    print(f'truth {k[0]:10s} rule says {k[1]:10s}: {tab[k]}')
