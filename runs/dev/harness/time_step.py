"""Time agent.step() (ms per replan) for several cell-7 sources on the same fixed frame stream.
usage: time_step.py A.py [B.py ...]   (run with CUDA_VISIBLE_DEVICES set to an otherwise idle GPU)"""
import os
import sys
import time

REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np
import torch

POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(100038)
n = int(g['sub_count'][i])
frames = [g['sub_frames'][i, j % n] for j in range(60)]
for path in sys.argv[1:]:
    ns = {'__name__': 'cell7'}
    exec(compile(open(path).read(), path, 'exec'), ns)
    agent = ns['GoalPlanningAgent'](POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25)
    times = []
    for rep in range(2):
        agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=100038)
        for k, f in enumerate(frames):
            torch.cuda.synchronize()
            t = time.time()
            agent.step(f)
            torch.cuda.synchronize()
            if rep == 1 and k >= 5:          # second pass, after warm-up
                times.append(time.time() - t)
    print(f'{os.path.basename(path):28s} {1000 * np.median(times):6.1f} ms per step (median of {len(times)})', flush=True)
    del agent
    torch.cuda.empty_cache()
