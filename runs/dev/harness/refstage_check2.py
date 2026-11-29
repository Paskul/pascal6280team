"""Reference stage per subgoal: the cell's image tower reading (final_F._vision_ref) vs the same clamped by the pickup
count (stage[j] <= number of reference pickups at subgoals <= j-1; pickups from boxsel.ref_pickups, image-only).
Truth (analysis only): goals-file placement steps (> 0; -1 = no placement) vs the subgoal steps.
usage: refstage_check2.py"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boxsel import describe, init_boxes, ref_pickups
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO)
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/final_F.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
res = {'image': [0, 0, 0], 'clamped': [0, 0, 0]}
nsub = 0
for i in range(300):
    n = int(g['sub_count'][i]); subs = g['sub_frames'][i, :n]; init = g['init_frames'][i]
    st = g['steps'][i]; st = st[st > 0]
    truth = np.array([int((st <= s).sum()) for s in g['sub_steps'][i, :n]])
    a = A.__new__(A); a.vzones = a._zones(np.asarray(init))
    img = np.array(a._vision_ref(subs)[0])
    idesc = describe(init); boxes = init_boxes(idesc)
    pk = sorted(j for j in ref_pickups(subs, idesc, boxes) if j is not None)
    cap = np.array([sum(p <= j - 1 for p in pk) for j in range(n)])
    clamped = np.minimum(img, cap)
    nsub += n
    for name, est in (('image', img), ('clamped', clamped)):
        d = est - truth
        res[name][0] += int((d != 0).sum()); res[name][1] += int(np.abs(d).max() > 1); res[name][2] += int((d != 0).any())
    if np.abs(clamped - truth).max() > 1 or (np.abs(img - truth).max() > 1):
        print(int(g['seeds'][i]), 'image', img.tolist(), '\n        clamped', clamped.tolist(), '\n        truth  ', truth.tolist())
print(f'300 scenes, {nsub} subgoals')
for k, (w, big, anyw) in res.items():
    print(f'{k:8s}: wrong subgoals {w} ({w / nsub:.3f}); scenes with an error > 1 stage {big}; scenes with any error {anyw}')
