#!/usr/bin/env python
"""Replay saved live frames through the dev cell's regrasp detector (no control influence) and line its
empty-lift triggers up with the privileged grasp events. usage: replay_regrasp.py RESULTS.jsonl [cfg-json]"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
DEV = REPO/'runs/dev'
sys.path.insert(0, str(REPO))
os.chdir(REPO)

ns = {'__name__': 'cell7'}
exec(compile((DEV/'cells/r2_dev.py').read_text(), 'cell7', 'exec'), ns)
cfg = dict(regrasp=True, trace=True, **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))
agent = ns['GoalPlanningAgent'](str(DEV/'ckpt/df-smwm-c1-sigma04.pt'), 'cuda', candidates=16, generate=16,
                                execute=1, tau=0.25, **cfg)
g = np.load(REPO/'dataset/goals/scripted-val300-every80/goals.npz')
row = {int(s): i for i, s in enumerate(g['seeds'])}
hits = misses = false = 0
for r in map(json.loads, open(DEV/sys.argv[1] if not Path(sys.argv[1]).is_absolute() else sys.argv[1])):
    if 'privfile' not in r:
        continue
    fpath = Path(str(DEV/r['privfile']).replace('.npz', '.frames.npz'))
    if not fpath.exists():
        continue
    frames = np.load(fpath)['frames']
    i = row[r['scene']]
    n = int(g['sub_count'][i])
    agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=0)
    agent.index = 5                       # arbitrary: we only look at when rewinds would fire
    fires = []
    for k, f in enumerate(frames):
        agent.calls = k
        before = len(agent.trace)
        agent._regrasp_update(f)
        if len(agent.trace) > before:
            fires.append(5 * k)
            agent.index = 5
    fails = [e['step'] for e in r['events'] if e['event'] == 'grasp_failure']
    lifts = [e['step'] for e in r['events'] if e['event'] in ('lift', 'regrasp')]
    print(f"scene {r['scene']} ({r['kind']}): grasp failures at {fails}, lifts at {lifts}; rewinds fire at {fires}")
    for f in fails:
        if any(0 <= x - f <= 150 or 0 <= f - x <= 60 for x in fires):
            hits += 1
        else:
            misses += 1
    false += sum(1 for x in fires if not any(0 <= x - f <= 150 or 0 <= f - x <= 60 for f in fails))
print(f'failures with a rewind nearby: {hits}, without: {misses}; rewinds not near a failure: {false}')
