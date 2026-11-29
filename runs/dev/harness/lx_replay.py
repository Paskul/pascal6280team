"""Replay the lift_xy trigger (cells/r7g_dev.py) on episodes saved with frames (analysis only): which executed blocks
would have been modified, and do they coincide with real (privileged) lifts? usage: lx_replay.py RESULTS.jsonl [Z N]"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO)
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7g_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
Z = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5


class Dummy:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _lx_touch = A._lx_touch


d = Dummy()
tot = dict(streaks=0, on=0, on_lift=0, lifts=0, lifts_cov=0, blocks_mod=0, blocks=0)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    act = pv['actions']
    lifts = [e['step'] // 5 for e in r['events'] if e['event'] in ('lift', 'regrasp')]
    fails = [e['step'] // 5 for e in r['events'] if e['event'] == 'grasp_failure']
    plc = [e['step'] // 5 for e in r['events'] if e['event'] in ('placement', 'drop')]
    tot['lifts'] += len(lifts)
    SQ = A._SQ_U
    fc = (np.clip(act[:, :, 3:], -1, 1) @ SQ).sum(1)
    CL = float(os.environ.get('CLOSE', 4.0))
    streak, on, mod = 0, False, set()
    starts = []
    for b in range(min(len(act), len(fr))):
        az = float(np.clip(act[b, :, 2], -1, 1).mean())
        if az <= Z:
            streak, on = 0, False
            continue
        if streak == 0:
            on = fc[max(0, b - 8):b].sum() > CL and d._lx_touch(fr[b][:128])
            tot['streaks'] += 1
            tot['on'] += on
            if on:
                starts.append(b)
                lift_ = any(-2 <= b - L <= 3 for L in lifts)
                tot['on_lift'] += lift_
                if not lift_:
                    kind = 'fail' if any(-8 <= b - F <= 4 for F in fails) else 'release' if any(0 <= b - P <= 10 for P in plc) else 'other'
                    tot[kind] = tot.get(kind, 0) + 1
        streak += 1
        if on and streak <= N:
            mod.add(b)
    tot['blocks_mod'] += len(mod)
    tot['blocks'] += len(act)
    for L in lifts:
        tot['lifts_cov'] += any(L - 1 <= b <= L + 2 for b in mod)
print(f"{tot['streaks']} z-up streaks, {tot['on']} start with a box touching the hand, "
      f"{tot['on_lift']} of those within -2..+3 blocks of a real lift; real lifts {tot['lifts']}, covered {tot['lifts_cov']}; "
      f"modified blocks {tot['blocks_mod']} of {tot['blocks']} ({tot['blocks_mod'] / max(1, tot['blocks']):.3f}); "
      f"false starts near a grasp failure {tot.get('fail', 0)}, after a release/drop {tot.get('release', 0)}, other {tot.get('other', 0)}")
