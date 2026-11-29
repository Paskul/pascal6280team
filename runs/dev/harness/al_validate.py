"""Validate the r7c alignment measurement inside the agent class on episodes saved with frames (analysis only)."""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/runs/dev/harness')
import numpy as np
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r7c_dev.py').read(), 'cell7', 'exec'), ns)
cfg = dict(escape="home", phase_sync=True, phase_source="vision", phase_mode="behind", inv_penalty=1.0, coherence=1.0, align=1.0)
ag = ns['GoalPlanningAgent'](REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
SEEDS, COUNT, SUB, INIT = list(g['seeds']), g['sub_count'], g['sub_frames'], g['init_frames']
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}
rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r: continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff): continue
        pv, fr = np.load(r['privfile']), np.load(ff)['frames']
        i = SEEDS.index(r['scene']); n = int(COUNT[i])
        ag.reset(SUB[i, :n], INIT[i], seed=r['scene']); ag._al_init()
        for a in attempts(r):
            if a['artifact']: continue
            o, s0 = a['obj'], a['step']; b = min(s0 // 5, len(fr) - 1)
            colour = r['objects'][o]['material']
            live = ag._al_touching(np.asarray(fr[b][:128]))
            if colour not in live or colour not in ag.al_ideal:
                rows.append((a['ok'], np.nan, np.nan)); continue
            mis = float(np.linalg.norm(live[colour][[0, 1, 4, 5]] - ag.al_ideal[colour]))
            tall = r['objects'][o]['size'][2] > .07
            dev = float(np.linalg.norm(pv['hand'][b, :2] - pv['object_pose'][s0, o, :2] - IDEAL[tall]))
            rows.append((a['ok'], dev, mis))
R = np.array(rows); ok = R[:, 0] == 1; m = ~np.isnan(R[:, 2])
print(f'{len(R)} attempts; measured {m.sum()} ({m.mean():.2f}); success {ok.mean():.2f}')
rk = lambda x: np.argsort(np.argsort(x))
print(f'in-agent misalignment: ok median {np.median(R[m & ok, 2]):.1f} px, fail {np.median(R[m & ~ok, 2]):.1f} px; '
      f'Spearman with true misalignment {np.corrcoef(rk(R[m, 2]), rk(R[m, 1]))[0, 1]:+.2f}')
for T in (4, 6, 8, 10):
    gate = m & (R[:, 2] > T)
    print(f'T={T:2d}px: gate fires on {gate.sum()} attempts (success there {ok[gate].mean():.2f}) vs {(m & ~gate).sum()} not (success {ok[m & ~gate].mean():.2f})')
