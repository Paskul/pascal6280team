#!/usr/bin/env python
"""Replay saved live frames through the dev cell's vision phase source; compare the debounced stack size
with the privileged count, and the reference stages with the reference timing. Analysis only."""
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
agent = ns['GoalPlanningAgent'](str(DEV/'ckpt/df-smwm-c1-sigma04.pt'), 'cuda', candidates=16, generate=16, execute=1,
                                tau=0.25, phase_sync=True, phase_source='vision')
g = np.load(REPO/'dataset/goals/scripted-val300-every80/goals.npz')
row = {int(s): i for i, s in enumerate(g['seeds'])}
tot = ok = 0
conf, racc = {}, []
for f in sys.argv[1:]:
    for r in map(json.loads, open(DEV/f)):
        if 'privfile' not in r:
            continue
        fp = DEV/r['privfile'].replace('.npz', '.frames.npz')
        if not fp.exists():
            continue
        fr = np.load(fp)['frames']
        cnt = r['timeline']['count']
        i = row[r['scene']]
        n = int(g['sub_count'][i])
        agent.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=0)
        stage, hold = agent._ref_phases()
        ss = g['sub_steps'][i, :n]
        ref = [p for p in g['steps'][i] if p > 0]
        true = np.array([sum(p <= s for p in ref) for s in ss])
        racc.append(float((np.array(stage) == true).mean()))
        for k in range(len(fr)):
            agent.vframe = fr[k]
            c, _ = agent._phase()
            conf[(cnt[k], c)] = conf.get((cnt[k], c), 0) + 1
            tot += 1
            ok += c == cnt[k]
        print(r['scene'], 'ref stage acc', round(racc[-1], 2), 'stages', ''.join(map(str, stage)), 'true', ''.join(map(str, true)), flush=True)
print(f'debounced stack size vs true count: {ok / tot:.3f} over {tot} blocks; ref stage acc {np.mean(racc):.2f}')
print('true -> est:', dict(sorted(conf.items())))
