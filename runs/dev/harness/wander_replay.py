"""Route 4 offline check (analysis only): streaks of calls in which nothing is held (privileged) and no free box blob
(not in the tower zone) is within D px of the hand centroid in either view. For each streak: length, and whether a
grasp attempt / placement followed within 100 blocks of its end (productive) or not.
usage: wander_replay.py FRAMES.jsonl [D]"""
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
D = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0


class Dm:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _zones = A._zones


d = Dm()
streaks = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    pose, hc = pv['object_pose'], pv['object_hand_contacts']
    zones = d._zones(np.asarray(g['init_frames'][seeds.index(r['scene'])]))
    att = [a['step'] // 5 for a in attempts(r) if not a['artifact']]
    plc = [e['step'] // 5 for e in r['events'] if e['event'] == 'placement']
    run = 0; start = None
    for b in range(len(fr)):
        s = 5 * b
        held = (hc[s] > 0).any() and pose[s, :, 2].max() > 0.06
        far = True
        f = fr[b][:128]
        for vi, z in enumerate(zones):
            hcen, near, blobs = d._al_view(f[:, vi * 128:(vi + 1) * 128])
            if hcen is None:
                continue
            for name, cy, cx, m in blobs:
                if z is not None and z[1] - 3 <= cx <= z[2] + 3 and cy <= z[0] + 2:
                    continue                                # inside the tower column: not a free box
                if np.hypot(cy - hcen[0], cx - hcen[1]) < D:
                    far = False
        if far and not held:
            run += 1; start = b if run == 1 else start
        else:
            if run:
                nxt_att = any(0 <= x - b <= 100 for x in att); nxt_pl = any(0 <= x - b <= 100 for x in plc)
                streaks.append((run, nxt_att, nxt_pl))
            run = 0
S = np.array(streaks, float)
print(f'D={D}: {len(S)} streaks; length quantiles {np.percentile(S[:, 0], [50, 90, 99]).round(0)}')
for N in (20, 30, 40, 60):
    sel = S[:, 0] >= N
    print(f'  streaks >= {N} calls: {int(sel.sum())}; followed by an attempt within 100 blocks {S[sel, 1].mean() if sel.any() else float("nan"):.2f}, by a placement {S[sel, 2].mean() if sel.any() else float("nan"):.2f}')
