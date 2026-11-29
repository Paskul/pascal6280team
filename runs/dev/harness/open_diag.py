"""Diagnostic of the opening approach (privileged labels only to SCORE, analysis only). Run the agent (cells/r7j_dev.py,
final_F config, N candidates at the start) for the first CALLS replans on SCENES; at each replan record for every
candidate the summed wrist command of its first 4 blocks (direction in the wrist-command xy plane) and its score;
privileged: the direction from the hand to each box. Reports: share of candidates heading to the reference's first
box (angle < 30 deg) vs other boxes, and whether the planner's pick / the lowest-cost candidates head there more.
usage: open_diag.py N_CANDS CALLS SCENE [SCENE ...]"""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.cache import STRIDE
from assignment.training.data.signals import hand_point
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r7j_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
NC, CALLS = int(sys.argv[1]), int(sys.argv[2])
cfg = {"escape": "home", "phase_sync": True, "phase_source": "vision", "phase_mode": "behind", "inv_penalty": 1.0,
       "coherence": 1.0, "start_cands": NC, "sc_calls": CALLS}
ag = A(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
# capture candidates and scores: wrap _imagine/_cost via the trace of pick
rec = {}
orig_cost = ag._cost
def cost_hook(pred, z):
    c = orig_cost(pred, z)
    rec['cost'] = c.detach().float().cpu().numpy()
    return c
ag._cost = cost_hook
orig_prop = ag._propose
def prop_hook(ctx, n, boosting):
    b, x = orig_prop(ctx, n, boosting)
    rec['blocks'] = b
    return b, x
ag._propose = prop_hook
tot = dict(n=0, ref=0, pick_ref=0, top4_ref=0, calls=0, ref_any=0)
J = 8
topj = np.zeros(J); cnt_j = 0
auc = np.zeros(J)
by_scene = []
for scene in map(int, sys.argv[3:]):
    i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
    ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
    env.reset(('init', scene)); env.env.resolution = 128
    objs = env.env.config.objects
    ref0 = sorted(range(len(objs)), key=lambda j: (objs[j].size[2], -objs[j].mass))[0]
    sc = []
    for k in range(CALLS):
        frame = np.concatenate(list(env.env.render()), axis=1)
        block = ag.step(frame)
        B = rec['blocks']
        raw = (B[:, :4] * torch.as_tensor(ag.a_std, device=B.device) + torch.as_tensor(ag.a_mean, device=B.device)).clamp(-1, 1)
        raw = raw.view(len(B), 4, STRIDE, -1)[..., :2].sum((1, 2)).float().cpu().numpy()          # (N, 2)
        hp = hand_point(env.env)[:2]
        pose = env.env.history[-1]['object_pose']
        dirs = [(pose[j, :2] - hp) for j in range(len(objs))]
        def heads(v, j):
            d = dirs[j]
            return np.dot(v, d) / (np.linalg.norm(v) * np.linalg.norm(d) + 1e-9) > np.cos(np.radians(30))
        h_ref = np.array([heads(v, ref0) for v in raw])
        cost = rec['cost']
        best = int(np.argmin(cost))
        top = np.argsort(cost)[:4]
        tot['n'] += len(raw); tot['ref'] += h_ref.sum(); tot['calls'] += 1
        tot['pick_ref'] += bool(heads(np.clip(block[:, :2], -1, 1).sum(0), ref0)); tot['top4_ref'] += h_ref[top].mean()
        tot['ref_any'] += bool(h_ref.any())
        sc.append(h_ref.mean())
        pred = ag.last_pred[0]                                   # (n, generate, 192)
        if h_ref.any() and (~h_ref).any():
            cnt_j += 1
            for j in range(min(J, len(ag.goals))):
                dj = (pred[:, -1] - ag.goals[j]).square().sum(-1).float().cpu().numpy()
                topj[j] += h_ref[np.argsort(dj)[:4]].mean()
                # AUC: P(cost of a ref-heading candidate < cost of another)
                a, b = dj[h_ref], dj[~h_ref]
                auc[j] += (a[:, None] < b[None]).mean()
        for s in range(STRIDE):
            env.step(block[s])
    env.close()
    by_scene.append((scene, objs[ref0].size[2] > .07, np.mean(sc)))
print(f"N={NC}: {tot['calls']} replans; candidates heading to the reference's first box {tot['ref'] / tot['n']:.2f}; "
      f"replans with at least one such candidate {tot['ref_any'] / tot['calls']:.2f}; lowest-cost-4 share {tot['top4_ref'] / tot['calls']:.2f}; "
      f"executed block heads there {tot['pick_ref'] / tot['calls']:.2f}")
print('replans with mixed candidates:', cnt_j, '| per target subgoal j: top-4 share heading to ref', np.round(topj / max(1, cnt_j), 2), ' AUC', np.round(auc / max(1, cnt_j), 2))
print('per scene share:', [(s, round(x, 2)) for s, _, x in by_scene])
