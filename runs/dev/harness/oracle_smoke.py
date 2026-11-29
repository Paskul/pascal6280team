"""Smoke test for nbeval3's simulator-oracle hook: restore exactness and seconds per decision.
usage: oracle_smoke.py SCENE STEPS"""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/runs/dev/harness'); os.chdir(REPO)
import numpy as np
import nbeval3
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.cache import STRIDE
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r3_dev.py').read(), 'cell7', 'exec'), ns)
g = np.load(nbeval3.GOALS)
scene, steps = int(sys.argv[1]), int(sys.argv[2])
i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
agent = ns['GoalPlanningAgent'](str(nbeval3.POLICY), 'cuda', candidates=16, generate=16, execute=1, tau=0.25)
agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
env.reset(('init', scene)); env.env.resolution = 128
st, log = dict(most=0, placed=0), []
hook = nbeval3.make_sim_oracle(env, agent, st, log)
agent.pick_hook = hook
most, bad, checks, pending = 0, 0, 0, None
for step in range(steps):
    if step % STRIDE == 0:
        if pending is not None:                       # real execution must equal the branch replay
            checks += 1; bad += int(not np.array_equal(env.env.data.qpos, pending))
        frame = np.concatenate(list(env.env.render()), axis=1)
        block = agent.step(frame)
        s0 = hook.snap()
        for a in block: env.step(a)
        qa = env.env.data.qpos.copy(); hook.restore(s0)
        for a in block: env.step(a)
        qb = env.env.data.qpos.copy(); hook.restore(s0)
        checks += 1; bad += int(not np.array_equal(qa, qb)); pending = qa
    _, _, term, trunc, info = env.step(block[step % STRIDE])
    most = max(most, int(info['placed'])); st['most'], st['placed'] = most, int(info['placed'])
a = np.array(log, float)
print(f'decisions {len(a)}, sec/decision {a[:,4].mean():.2f}, any_gain {(a[:,0]>0).mean():.2f}, '
      f'changed {a[:,2].mean():.2f}; exactness mismatches {bad}/{checks}; placed peak {most}')
