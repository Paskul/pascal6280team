#!/usr/bin/env python
"""Idea 52 audit: how often do sampled candidate chunks exceed the [-1, 1] action bounds, and does
scoring the clipped (executed) chunk instead of the raw sample change the planner's choice?

Uses real latents logged by an earlier closed-loop run (results/s4_tau05.z, 32 episodes, plus the
active subgoal index from that run's trace). Context = 1 real frame (no past actions) for simplicity.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
sys.path.insert(0, str(REPO))
os.chdir(REPO)
import torch  # noqa: E402

DEV = REPO/'runs/dev'
ns = {'__name__': 'cell7'}
exec(compile((DEV/'cells/final_A.py').read_text(), 'cell7', 'exec'), ns)
agent = ns['GoalPlanningAgent'](str(DEV/'ckpt/df-smwm-c1-sigma04.pt'), 'cuda', candidates=16, generate=16,
                                execute=1, tau=0.25)
rows = {(r['scene']): r for r in map(json.loads, open(DEV/'results/s4_tau05.jsonl')) if 'scene' in r}
rng = np.random.default_rng(0)
a_mean = torch.tensor(agent.a_mean, device='cuda')
a_std = torch.tensor(agent.a_std, device='cuda')
stats = dict(n=0, clip_entry=0., clip_entry_wrist=0., clip_entry_finger=0., cand_any_first=0., cand_any=0.,
             excess=[], changed=0, cost_rel=[])
agent.generator.manual_seed(0)
for scene, r in sorted(rows.items()):
    zf = np.load(DEV/r['zfile'] if not Path(r['zfile']).is_absolute() else r['zfile'])
    Z = torch.from_numpy(zf['z'].astype(np.float32)).cuda()
    R = torch.from_numpy(zf['R'].astype(np.float32)).cuda()      # [init, goals]
    m_of_k = {t['k']: t['m'] for t in r['trace'] if 'k' in t}
    for k in rng.choice(len(Z), 30, replace=False):
        z = Z[k]
        m = m_of_k.get(int(k), 0)
        goal = R[m+1]
        ctx = ((z-agent.z_mean)/agent.z_std)[None, None]
        blocks = agent._sample(ctx, 16).float()                   # (16, 16, 125) standardized
        raw = blocks*a_std+a_mean
        over = (raw.abs() > 1)
        per = over.view(16, 16, 5, 25)
        stats['n'] += 1
        stats['clip_entry'] += over.float().mean().item()
        stats['clip_entry_wrist'] += per[..., :3].float().mean().item()
        stats['clip_entry_finger'] += per[..., 3:].float().mean().item()
        stats['cand_any_first'] += per[:, 0].flatten(1).any(1).float().mean().item()
        stats['cand_any'] += per.flatten(1).any(1).float().mean().item()
        if over.any():
            stats['excess'].append(((raw.abs()-1).clamp(min=0)[over]).mean().item())
        clipped = (raw.clamp(-1, 1)-a_mean)/a_std
        agent.frames, agent.executed = [z], []
        p0 = agent._imagine(blocks)[0][:, -1]
        p1 = agent._imagine(clipped)[0][:, -1]
        c0, c1 = (p0-goal).square().sum(-1), (p1-goal).square().sum(-1)
        stats['changed'] += int(c0.argmin() != c1.argmin())
        stats['cost_rel'].append(((c1-c0).abs()/c0.std()).mean().item())
n = stats['n']
print(json.dumps(dict(states=n,
                      entries_clipped=round(stats['clip_entry']/n, 4),
                      wrist_entries_clipped=round(stats['clip_entry_wrist']/n, 4),
                      finger_entries_clipped=round(stats['clip_entry_finger']/n, 4),
                      candidates_with_clip_in_first_block=round(stats['cand_any_first']/n, 3),
                      candidates_with_any_clip=round(stats['cand_any']/n, 3),
                      mean_excess_when_clipped=round(float(np.mean(stats['excess'])), 4) if stats['excess'] else 0,
                      winner_changed=round(stats['changed']/n, 3),
                      mean_cost_change_in_candidate_sd=round(float(np.mean(stats['cost_rel'])), 3)), indent=1))
