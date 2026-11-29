"""Feed identical frames to two agent classes (same seed) and report the first step where their (stream jumps between early and late stages, to exercise index jumps)
sampled chunks, costs or chosen actions differ.  usage: equiv_check.py A.py B.py '{cfgB}' [steps]"""
import json
import os
import sys

os.environ['MUJOCO_GL'] = 'egl'
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np
import torch

POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
fa, fb, cfgb = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 30


def load(path):
    ns = {'__name__': 'cell7'}
    exec(compile(open(path).read(), path, 'exec'), ns)
    return ns['GoalPlanningAgent']


g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(100038)
n = int(g['sub_count'][i])
A = load(fa)(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25)
B = load(fb)(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfgb)
for ag in (A, B):
    ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=100038)
print('goal latents equal:', torch.equal(A.goals, B.goals))
# frames: the subgoal frames themselves, in order (a fixed, realistic input stream)
order = [0] * 6 + [n - 2] * 8 + [n // 2] * 8 + [2] * 6 + [n - 1] * 8 + list(range(n))
frames = [g["sub_frames"][i, order[j % len(order)]] for j in range(steps)]
for k, f in enumerate(frames):
    ga, gb = A.generator.get_state(), B.generator.get_state()
    a, b = A.step(f), B.step(f)
    same_rng = torch.equal(ga, gb)
    ca, cb = A.last_distance, B.last_distance
    dc = (ca - cb).abs().max().item() if ca is not None and cb is not None else float('nan')
    if k % 25 == 0: print(f'step {k}: index A {A.index} B {B.index} esc A {A.esc["n"]} B {B.esc["n"]} state {A.esc["state"]}')
    if not np.array_equal(a, b) or dc != 0 or not same_rng or A.index != B.index:
        print(f'step {k}: rng-state-equal {same_rng}, max |cost diff| {dc:.3e}, '
              f'argmin {int(ca.argmin())} vs {int(cb.argmin())}, actions equal {np.array_equal(a, b)}')
        if k > 3:
            break
else:
    print(f'all {steps} steps identical')
