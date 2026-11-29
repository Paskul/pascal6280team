"""Debug the tower-height cue during a carry: per call, the measured tower height h, whether the hand was clear,
the last clear height, v_over, the hold cue and the squeeze state (dev class r6f). usage: debug_tower.py [calls] [scene]"""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.cache import STRIDE
ns = {'__name__': 'cell7'}
exec(compile(open(REPO + '/runs/dev/cells/r6f_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
POLICY = REPO + '/runs/dev/ckpt/df-smwm-c1-sigma04.pt'
calls = int(sys.argv[1]) if len(sys.argv) > 1 else 160
scene = int(sys.argv[2]) if len(sys.argv) > 2 else 100038
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
i = list(g['seeds']).index(scene); n = int(g['sub_count'][i])
cfg = {"escape": "home", "phase_sync": True, "phase_source": "vision", "phase_mode": "behind", "inv_penalty": 1.0,
       "squeeze": 0.4, "sq_gate": 1.0, "sq_tower": True, "trace": True}
ag = A(POLICY, 'cuda', candidates=16, generate=16, execute=1, tau=0.25, **cfg)
ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=scene)
orig = ag._tower_height
log = {}
def wrapped(frame, masks=None):
    h, clear = orig(frame, masks)
    log['h'], log['clear'] = h, clear
    return h, clear
ag._tower_height = wrapped
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
env.reset(('init', scene)); env.env.resolution = 128
for k in range(calls):
    frame = np.concatenate(list(env.env.render()), axis=1)
    block = ag.step(frame)
    pv = env.env.privileged() if hasattr(env.env, 'privileged') else None
    zmax = float(pv['object_pose'][:, 2].max()) if pv is not None else float('nan')
    ev = [t['sq'] for t in ag.trace if t['k'] == k and 'sq' in t]
    if ag.ph_hold or ag.sq_debt or ev or k % 20 == 0:
        print(f"k={k:3d} h={log.get('h', float('nan')):6.1f} clear={log.get('clear')} clear_h={ag.v_clear_h:6.1f} over={ag.v_over} "
              f"hold={ag.ph_hold} count={ag.ph_count} debt={ag.sq_debt:.2f} add={len(ag.sq_add)} sq={ev} max box z={zmax:.3f}", flush=True)
    for s in range(STRIDE):
        env.step(block[s])
env.close()
