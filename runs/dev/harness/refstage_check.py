"""How often is the cell's reference stage per subgoal (image tower height, final_F._vision_ref) wrong, and does a
pickup-order rule do better? Truth (analysis only): the goals file's reference placement steps vs the subgoal steps.
Pickup rule: stage[j] = number of reference pickups p_k (boxsel.ref_pickups, image-only) with p_k + LAG <= j.
usage: refstage_check.py [first last]"""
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
a0, a1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 300)
bad_img, bad_pk = {1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}
wrong_sub_img = {1: 0, 2: 0, 3: 0}; wrong_sub_pk = {1: 0, 2: 0, 3: 0}; nsub = 0; nsc = 0
for i in range(a0, a1):
    n = int(g['sub_count'][i]); subs = g['sub_frames'][i, :n]; init = g['init_frames'][i]
    truth = np.array([int((g['steps'][i] <= s).sum()) for s in g['sub_steps'][i, :n]])
    a = A.__new__(A); a.vzones = a._zones(np.asarray(init))
    img, _ = a._vision_ref(subs)
    img = np.array(img)
    idesc = describe(init); boxes = init_boxes(idesc)
    pk = sorted(j for j in ref_pickups(subs, idesc, boxes) if j is not None)
    nsc += 1; nsub += n
    for lag in (1, 2, 3):
        st = np.array([sum(p + lag <= j for p in pk) for j in range(n)])
        w = int((st != truth).sum()); wrong_sub_pk[lag] += w; bad_pk[lag] += int(w > 0)
    w = int((img != truth).sum()); wrong_sub_img[1] += w; bad_img[1] += int(np.abs(img - truth).max() > 1)
    if np.abs(img - truth).max() > 1:
        print('scene', int(g['seeds'][i]), 'image', img.tolist(), 'truth', truth.tolist(), 'pickups', pk)
print(f'{nsc} scenes, {nsub} subgoals')
print(f'image tower reading: wrong subgoals {wrong_sub_img[1]} ({wrong_sub_img[1] / nsub:.3f}); scenes with an error > 1 stage: {bad_img[1]}')
for lag in (1, 2, 3):
    print(f'pickup rule lag {lag}: wrong subgoals {wrong_sub_pk[lag]} ({wrong_sub_pk[lag] / nsub:.3f}); scenes with any error {bad_pk[lag]}')
