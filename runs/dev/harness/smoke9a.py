"""Smoke test of r9a_dev switches on one scene (closed loop, real env): prints the trace events and the outcome.
usage: smoke9a.py CELL.py '{cfg}' SCENE [calls]"""
import json, os, sys
os.environ['MUJOCO_GL'] = 'egl'
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
path, cfg, scene = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
calls = int(sys.argv[4]) if len(sys.argv) > 4 else 359
ns = {'__name__': 'cell7'}
exec(compile(open(path).read(), path, 'exec'), ns)
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
ag = ns['GoalPlanningAgent'](POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
ag.tracing = True
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
env.reset(('init', scene)); env.env.resolution = 128
poses = []
for k in range(calls):
    frame = np.concatenate(list(env.env.render()), axis=1)
    poses.append(env.env.privileged()['object_pose'][:, :3].copy())
    a = ag.step(frame)
    for s in range(STRIDE):
        env.step(a[s])
for t in ag.trace:
    if any(key in t for key in ('rg', 'sm', 'esc')):
        k = t['k']
        P = poses[min(k, len(poses) - 1)]
        print(t, ' true boxes xy:', [tuple(np.round(P[o, :2], 3)) + (round(float(P[o, 2]), 3),) for o in range(len(P))])
print('final stack count (image):', ag.ph_count, ' true score:', env.env.score().get('object_indices'))
