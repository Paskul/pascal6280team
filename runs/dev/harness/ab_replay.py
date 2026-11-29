"""Replay the abort trigger (cells/r7i_dev.py) on episodes saved with frames (analysis only): closing onsets with no
box held and image misalignment > T; how many precede a real grasp attempt and how those attempts ended.
usage: ab_replay.py RESULTS.jsonl [T]"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7i_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
T = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _al_touching = A._al_touching
    _al_init = A._al_init


onsets = fires = fires_att = fires_fail = 0
att_total = att_fail = 0
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    act, pose, hc = pv['actions'], pv['object_pose'], pv['object_hand_contacts']
    i = seeds.index(r['scene']); n = int(g['sub_count'][i])
    d = D(); d.vgoals = [np.asarray(f) for f in g['sub_frames'][i, :n]]; d.vinit_frame = np.asarray(g['init_frames'][i])
    d._al_init()
    fc = (np.clip(act[:, :, 3:], -1, 1) @ A._SQ_U).sum(1)
    att = [a for a in attempts(r) if not a['artifact']]
    att_total += len(att); att_fail += sum(1 - a['ok'] for a in att)
    for b in range(1, min(len(fc), len(fr))):
        if not (fc[b] > 1 and fc[b - 1] <= 1):
            continue
        s = 5 * b
        if (hc[s] > 0).any() and pose[s, :, 2].max() > 0.06:
            continue
        onsets += 1
        live = d._al_touching(fr[b][:128])
        mis = [float(np.linalg.norm(v[[0, 1, 4, 5]] - d.al_ideal[c])) for c, v in live.items() if c in d.al_ideal]
        if not mis or min(mis) <= T:
            continue
        fires += 1

        nxt = [a for a in att if 0 <= a['step'] // 5 - b <= 4]
        if nxt:
            fires_att += 1; fires_fail += 1 - nxt[0]['ok']
print(f'T={T}: {onsets} closing onsets without a held box; trigger fires {fires}; followed by a real attempt within 4 blocks '
      f'{fires_att} (of which failed {fires_fail}); all attempts {att_total}, failed {att_fail}')
