"""Route 1, training-free variants (analysis only; privileged labels only to SCORE). At each real grasp attempt start
(BACK blocks earlier), v = hand centroid - centroid of the touching blob of the attempted box's colour (4D, both
views). Estimate of the needed world correction = -M^+ (v - v_ref) (horizontal part, cm), with M the in-episode
pixel-per-command map (ridge over the last 80 executed blocks, as in the agent). References v_ref:
  expert  : the colour's reference from the expert subgoal frames (the agent's al_ideal; what al_act used)
  self    : median v at this episode's earlier SUCCESSFUL attempts (success is visible in the images)
  global  : leave-one-episode-out median v over successful attempts of the other episodes (a calibration constant)
Also the slope check: damping factor that best matches magnitudes.
usage: selfcal_replay.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7k_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
IDEAL = {False: np.array([0.005, 0.036]), True: np.array([0.008, 0.039])}
BACK = int(os.environ.get('BACK', 0))


class D:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _al_touching = A._al_touching
    _al_init = A._al_init
    _sv_hand = A._sv_hand


rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        ff = pf.replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        pv, fr = np.load(pf), np.load(ff)['frames']
        act, hand, pose = pv['actions'], pv['hand'], pv['object_pose']
        i = seeds.index(r['scene']); n = int(g['sub_count'][i])
        d = D(); d.vgoals = [np.asarray(f) for f in g['sub_frames'][i, :n]]; d.vinit_frame = np.asarray(g['init_frames'][i])
        d._al_init()
        att = sorted([a for a in attempts(r) if not a['artifact']], key=lambda a: a['step'])
        # servo pairs per block, so the map at block b uses blocks < b only
        hp = [d._sv_hand(fr[b][:128]) for b in range(len(fr))]
        prev_ok_v = {}
        for a in att:
            b = a['step'] // 5 - BACK
            if b < 25 or b >= len(fr):
                continue
            pairs = []
            for k in range(max(1, b - 80), b):
                if hp[k] is None or hp[k - 1] is None:
                    continue
                w = np.clip(act[k - 1, :, :3], -1, 1).sum(0); dd = hp[k] - hp[k - 1]
                if np.abs(w).sum() > 0.05 and np.abs(dd).max() < 15:
                    pairs.append((w, dd))
            if len(pairs) < 20:
                continue
            W = np.stack([p[0] for p in pairs]); Dm = np.stack([p[1] for p in pairs])
            M = np.linalg.solve(W.T @ W + 0.5 * np.eye(3), W.T @ Dm).T
            o = a['obj']; col = r['objects'][o]['material']; tall = r['objects'][o]['size'][2] > .07
            live = d._al_touching(fr[b][:128])
            if col not in live:
                continue
            v = live[col][[0, 1, 4, 5]]
            need = -(hand[b, :2] - pose[5 * b, o, :2] - IDEAL[tall]) * 100
            refs = {'expert': d.al_ideal.get(col)}
            selfs = [x for x in prev_ok_v.get('all', [])]
            refs['self'] = np.median(np.stack(selfs), 0) if selfs else None
            rows.append(dict(ep=r['scene'], ok=a['ok'], v=v, M=M, need=need, refs=refs, tall=tall))
            if a['ok']:
                prev_ok_v.setdefault('all', []).append(v)
# global (leave-one-episode-out) reference
for rw in rows:
    others = [x['v'] for x in rows if x['ok'] and x['ep'] != rw['ep']]
    rw['refs']['global'] = np.median(np.stack(others), 0)


def est(rw, ref):
    dw = np.linalg.lstsq(rw['M'], -(rw['v'] - ref), rcond=None)[0]
    return dw[:2] * 1.5


print(f'{len(rows)} attempts with a map and a measurement (BACK={BACK}); needed correction median '
      f'{np.median([np.linalg.norm(x["need"]) for x in rows]):.1f} cm')
for name in ('expert', 'self', 'global'):
    R = [(est(x, x['refs'][name]), x['need']) for x in rows if x['refs'][name] is not None]
    E = np.array([a for a, b in R]); N = np.array([b for a, b in R])
    cos = (E * N).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(N, axis=1) + 1e-9)
    big = np.linalg.norm(N, axis=1) > 1.0
    k = (E * N).sum() / max((E * E).sum(), 1e-9)                  # best scalar damping of the estimate
    resid = np.median(np.linalg.norm(N - k * E, axis=1)); base = np.median(np.linalg.norm(N, axis=1))
    print(f'{name:7s} n={len(R):3d} cos median {np.median(cos):+.2f} (>0.5: {np.mean(cos > .5):.2f}); |needed|>1cm n={big.sum()}: '
          f'cos median {np.median(cos[big]):+.2f} (>0.5: {np.mean(cos[big] > .5):.2f}); est median {np.median(np.linalg.norm(E, axis=1)):.1f} cm; '
          f'best damping {k:.2f} -> residual {resid:.2f} cm vs {base:.2f} cm uncorrected')
