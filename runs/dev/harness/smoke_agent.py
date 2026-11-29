"""Functional smoke test of a dev agent file: construct, reset, run N blocks in the real env."""
import json, os, sys, time
os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
src, cfgs, blocks = sys.argv[1], [json.loads(c) for c in sys.argv[2:-1]], int(sys.argv[-1])
ns = {'__name__': 'cell7'}; exec(compile(open(src).read(), 'cell7', 'exec'), ns)
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(100038); n = int(g['sub_count'][i])
policy = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
for cfg in cfgs:
    agent = ns['GoalPlanningAgent'](policy, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
    for rep in range(2):   # twice: checks reset() clears state (evaluator reuses agents)
        agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=100038)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=blocks * STRIDE, terminate_on_ground=False), 100038)
        env.reset(('init', 100038)); env.env.resolution = 128
        t, acts = time.time(), []
        for step in range(blocks * STRIDE):
            if step % STRIDE == 0:
                block = agent.step(np.concatenate(list(env.env.render()), axis=1))
                assert block.shape == (5, 25) and block.dtype == np.float32, (block.shape, block.dtype)
                assert np.abs(block).max() <= 1, np.abs(block).max()
                assert isinstance(agent.index, int)
                acts.append(block.copy())
            env.step(block[step % STRIDE])
        env.close()
        print(cfg, f'rep {rep}: {blocks} blocks in {time.time()-t:.1f}s, index {agent.index}, '
              f'pos {getattr(agent, "pos", None)}, act md5 {__import__("hashlib").md5(np.stack(acts).tobytes()).hexdigest()[:10]}', flush=True)
