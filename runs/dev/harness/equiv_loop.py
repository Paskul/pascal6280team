"""Closed-loop equivalence check: run the real env with agent A (cell file A, config cfgA) and feed every frame
to agent B (cell file B, config cfgB) too; report the first call where their actions, costs or RNG states differ.
Exercises the image cues (hold, stack count) and anything that depends on real carries, unlike equiv_check.py.

usage: equiv_loop.py A.py '{cfgA}' B.py '{cfgB}' [calls] [scene]"""
import json
import os
import sys

os.environ['MUJOCO_GL'] = 'egl'
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np
import torch
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig

POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
fa, cfga, fb, cfgb = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4])
calls = int(sys.argv[5]) if len(sys.argv) > 5 else 150
scene = int(sys.argv[6]) if len(sys.argv) > 6 else 100038


def load(path):
    ns = {'__name__': 'cell7'}
    exec(compile(open(path).read(), path, 'exec'), ns)
    return ns['GoalPlanningAgent']


g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(scene)
n = int(g['sub_count'][i])
A = load(fa)(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfga)
B = load(fb)(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfgb)
for ag in (A, B):
    ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
    ag.tracing = True
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
env.reset(('init', scene))
env.env.resolution = 128
diff = None
for k in range(calls):
    frame = np.concatenate(list(env.env.render()), axis=1)
    ga, gb = A.generator.get_state(), B.generator.get_state()
    a, b = A.step(frame), B.step(frame)
    ca, cb = A.last_distance, B.last_distance
    dc = (ca - cb).abs().max().item() if ca is not None and cb is not None else 0.0
    if not np.array_equal(a, b) or dc != 0 or not torch.equal(ga, gb) or A.index != B.index:
        diff = (k, np.abs(a - b).max(), dc, A.index, B.index)
        break
    for s in range(STRIDE):
        env.step(a[s])
env.close()


def kinds(ag):
    out = {}
    for t in ag.trace:
        for key in ('sq', 'esc'):
            if key in t:
                out[f'{key}:{t[key]}'] = out.get(f'{key}:{t[key]}', 0) + 1
    return out


print('A trace', kinds(A), '| B trace', kinds(B))
print(f'first difference at call {diff[0]}: max |action diff| {diff[1]:.3e}, max |cost diff| {diff[2]:.3e}, '
      f'index {diff[3]} vs {diff[4]}' if diff else f'all {calls} calls identical (actions, costs, RNG, index)')
