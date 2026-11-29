"""Crash/smoke test of r6_dev switches in the real env (lowered triggers). usage: smoke3.py SPEC [calls]"""
import json, os, sys, time, traceback
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.cache import STRIDE
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r7o_dev.py').read(), 'cell7', 'exec'), ns)
POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
scene = int(sys.argv[3]) if len(sys.argv) > 3 else 100038; i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
calls = int(sys.argv[2]) if len(sys.argv) > 2 else 30
low = {}
for line in open(sys.argv[1]):
    if not line.strip() or line.startswith('#'): continue
    name, cfg = line.strip().split('|', 1); cfg = json.loads(cfg)
    cfg.update({k: v for k, v in low.items() if any(k.startswith(p) for p in cfg)}); cfg['trace'] = True
    try:
        agent = ns['GoalPlanningAgent'](POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
        agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
        env.reset(('init', scene)); env.env.resolution = 128
        t0, ts = time.time(), []
        for step in range(calls * STRIDE):
            if step % STRIDE == 0:
                frame = np.concatenate(list(env.env.render()), axis=1)
                torch.cuda.synchronize(); t = time.time(); block = agent.step(frame); torch.cuda.synchronize()
                ts.append(time.time() - t)
                assert block.shape == (5, 25) and block.dtype == np.float32 and np.abs(block).max() <= 1, block
            env.step(block[step % STRIDE])
        env.close()
        ev = {}
        for r in agent.trace:
            for k in ('esc', 'guard', 'boost', 'sq', 'lx', 'gx', 'rx', 'ab', 'fs', 'al2', 'er', 'wander', 'pl2'):
                if k in r: ev[f"{k}:{r[k] if k in ('esc', 'sq', 'lx', 'gx', 'rx', 'ab', 'fs') else ''}"] = ev.get(f"{k}:{r[k] if k in ('esc', 'sq', 'lx', 'gx', 'rx', 'ab', 'fs') else ''}", 0) + 1
        print(f'{name:16s} ok  {1000*np.median(ts[3:]):6.0f} ms/step  index {agent.index}  events {ev}', flush=True)
    except Exception:
        print(f'{name:16s} FAILED\n' + traceback.format_exc(), flush=True)
