"""Smoke test of the route-B opening move (cells/r8a_dev.py): run CALLS calls on each scene, print the trace and the
privileged hand point / box positions (analysis only).  usage: smoke8a.py CFG-JSON CALLS SCENE [SCENE ...]"""
import json, os, sys
os.environ['MUJOCO_GL'] = 'egl'
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.signals import hand_point
ns = {'__name__': 'cell7'}
exec(compile(open(os.environ.get('CELL', REPO + '/runs/dev/cells/r8a_dev.py')).read(), 'cell7', 'exec'), ns)
cfg = json.loads(sys.argv[1]); calls = int(sys.argv[2])
ag = ns['GoalPlanningAgent'](REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', candidates=16, generate=16, execute=1,
                             tau=0.25, trace=True, **cfg)
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
for scene in map(int, sys.argv[3:]):
    i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
    ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
    env.reset(('init', scene)); env.env.resolution = 128
    objs = env.env.config.objects
    ref = sorted(range(len(objs)), key=lambda j: (objs[j].size[2], -objs[j].mass))
    pose0 = env.env.history[-1]['object_pose'][:, :3].copy()
    print(f'scene {scene}: ref order {ref}, ref first box xyz {pose0[ref[0]].round(3)}, boxes img {[(b["c"], np.round(b["xyz"], 3).tolist()) for b in ag.bx]}'
          f' pickups {ag.bx_pk} stage_box {ag.stage_box}')
    for k in range(calls):
        frame = np.concatenate(list(env.env.render()), axis=1)
        block = ag.step(frame)
        if k % int(os.environ.get('EVERY', 4)) == 0 or k < int(os.environ.get('FIRST', 12)):
            print(f'  call {k:3d} index {ag.index:2d} hand {hand_point(env.env).round(3)} block wrist sum {block[:, :3].sum(0).round(2)}')
        for s in range(STRIDE):
            env.step(block[s])
    print('  trace:', [t for t in ag.trace if 'om' in t or 'rt' in t or 'sm' in t or 'esc' in t or 'fm' in t or 'pm' in t or 'pf' in t])
    env.close()
