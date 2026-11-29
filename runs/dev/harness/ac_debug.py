"""Run one episode with the r7d servo and report the in-episode calibration fit (R^2) and servo activity."""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.cache import STRIDE
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r7e_dev.py').read(), 'cell7', 'exec'), ns)
cfg = dict(escape="home", phase_sync=True, phase_source="vision", phase_mode="behind", inv_penalty=1.0, coherence=1.0,
           align=0.0, al_T=6.0, servo_al=0.0, al_act=0.3, trace=True)
scene = int(sys.argv[2]) if len(sys.argv) > 2 else 100038
ag = ns['GoalPlanningAgent'](REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
env.reset(('init', scene)); env.env.resolution = 128
calls = int(sys.argv[1]) if len(sys.argv) > 1 else 150
for k in range(calls):
    frame = np.concatenate(list(env.env.render()), axis=1)
    block = ag.step(frame)
    for s in range(STRIDE):
        env.step(block[s])
env.close()
W = np.stack([p[0] for p in ag.sv_pairs]); D = np.stack([p[1] for p in ag.sv_pairs])
M = ag._sv_map()
pred = W @ M.T
r2 = 1 - ((D - pred) ** 2).sum(0) / ((D - D.mean(0)) ** 2).sum(0)
print(f'pairs {len(W)}; R^2 per pixel axis (view1 y, x, view2 y, x): {np.round(r2, 2)}')
print('map M (px per summed wrist command):\n', np.round(M, 2))
from collections import Counter
print('trace', Counter(k for t in ag.trace for k in t if k in ('al', 'sv', 'ac', 'esc')), 'sv events', sum('sv' in t for t in ag.trace))
ac = [t for t in ag.trace if 'ac' in t]
print('corrections:', len(ac), 'horizontal error (cm) / pixel misalignment:', [(t['ac'], t['mis']) for t in ac][:30])
