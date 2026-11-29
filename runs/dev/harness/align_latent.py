"""Does the world-model latent see grasp misalignment? On episodes saved with frames: at each real grasp attempt
start, (a) privileged xy deviation of the hand from the typical successful hand-box offset, (b) latent distance of
the live frame to its nearest subgoal (in units of that subgoal's gap). Analysis only.
usage: align_latent.py RESULTS.jsonl (episodes with .frames.npz)"""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/runs/dev/harness')
import numpy as np, torch
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/final_E.py').read(), 'cell7', 'exec'), ns)
ag = ns['GoalPlanningAgent'](REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt', 'cuda', candidates=16, generate=16, execute=1, tau=0.25)
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}     # from align analysis (final_E runs)
rows = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r: continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(REPO, 'runs/dev', r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff): continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    i = list(g['seeds']).index(r['scene']); n = int(g['sub_count'][i])
    with torch.no_grad():
        G = ag._encode(np.asarray(g['sub_frames'][i, :n]))
        init = ag._encode(np.asarray(g['init_frames'][i])[None])
        gap = (G - torch.cat([init, G[:-1]])).square().sum(-1)
    for a in attempts(r):
        if a['artifact']: continue
        o, s0 = a['obj'], a['step']; b = min(s0 // 5, len(fr) - 1)
        tall = r['objects'][o]['size'][2] > .07
        dev = float(np.linalg.norm(pv['hand'][b, :2] - pv['object_pose'][s0, o, :2] - IDEAL[tall]))
        with torch.no_grad():
            z = ag._encode(np.asarray(fr[b][:128])[None])[0]
            d = (G - z).square().sum(-1) / gap
        j = int(d.argmin())
        rows.append((a['ok'], dev, float(d.min()), j))
rows = np.array(rows)
ok = rows[:, 0] == 1
print(f'{len(rows)} attempts, success {ok.mean():.2f}')
print(f'privileged misalignment: ok median {100*np.median(rows[ok,1]):.1f} cm, fail {100*np.median(rows[~ok,1]):.1f} cm')
print(f'latent nearest-subgoal distance (gap units): ok median {np.median(rows[ok,2]):.2f}, fail {np.median(rows[~ok,2]):.2f}')
print(f'corr(misalignment, latent distance) = {np.corrcoef(rows[:,1], rows[:,2])[0,1]:+.2f}')
