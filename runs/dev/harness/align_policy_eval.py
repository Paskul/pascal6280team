"""Route 1: expected grasp-success change of a thresholded, damped alignment correction (analysis only).
1) From the final_F controls (privileged): P(success | deviation |hand - box - IDEAL| at the attempt start), binned.
2) On episodes saved with frames, BACK blocks before each real attempt, as the agent would measure it: the touching
   blob nearest the hand centroid (same colour in both views, no privileged colour), v = hand - blob (4D), the
   in-episode pixel-per-command map M, est = -M^+ (v - v_ref) (cm). Policy: if |est| > T apply c = min(k |est|, cap)
   in est's direction; new deviation = |c - need|. Report expected success before/after per policy.
usage: align_policy_eval.py FRAMES.jsonl [FRAMES.jsonl ...]"""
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
BACK = int(os.environ.get('BACK', 2))

# 1) success vs deviation from the controls
dev_ok = []
for p in ('r6_E_coh10_s1', 'r6_E_coh10_s0b', 'r6_E_coh10_s0a'):
    for l in open(f'{DEV}/results/{p}.jsonl'):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        pv = np.load(r['privfile']); hand, pose = pv['hand'], pv['object_pose']
        for a in attempts(r):
            if a['artifact']:
                continue
            o = a['obj']; tall = r['objects'][o]['size'][2] > .07; b = a['step'] // 5
            dev_ok.append((np.linalg.norm(hand[b, :2] - pose[a['step'], o, :2] - IDEAL[tall]) * 100, a['ok']))
DO = np.array(dev_ok)
edges = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 4, 100])
psucc = np.array([DO[(DO[:, 0] >= lo) & (DO[:, 0] < hi), 1].mean() for lo, hi in zip(edges[:-1], edges[1:])])
print('P(success | deviation cm):', ' '.join(f'[{lo:g},{hi:g}) {p:.2f}' for lo, hi, p in zip(edges[:-1], edges[1:], psucc)))
P = lambda d: psucc[np.clip(np.searchsorted(edges, d, side='right') - 1, 0, len(psucc) - 1)]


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
        hp = [d._sv_hand(fr[b][:128]) for b in range(len(fr))]
        for a in sorted([a for a in attempts(r) if not a['artifact']], key=lambda a: a['step']):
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
            W = np.stack([p_[0] for p_ in pairs]); Dm = np.stack([p_[1] for p_ in pairs])
            M = np.linalg.solve(W.T @ W + 0.5 * np.eye(3), W.T @ Dm).T
            live = d._al_touching(fr[b][:128])                 # per colour: [hy-by, hx-bx, by, bx] x 2 views
            if not live:
                continue
            col = min(live, key=lambda c: np.hypot(*live[c][[0, 1]]) + np.hypot(*live[c][[4, 5]]))   # nearest to the hand
            v = live[col][[0, 1, 4, 5]]
            o = a['obj']; tall = r['objects'][o]['size'][2] > .07
            need = -(hand[b + BACK, :2] - pose[a['step'], o, :2] - IDEAL[tall]) * 100     # deviation at the attempt start
            rows.append(dict(ep=r['scene'], ok=a['ok'], v=v, M=M, need=need, expert=d.al_ideal.get(col), right=(r['objects'][o]['material'] == col)))
for rw in rows:
    others = [x['v'] for x in rows if x['ok'] and x['ep'] != rw['ep']]
    rw['global'] = np.median(np.stack(others), 0)
print(f'{len(rows)} attempts (BACK={BACK}); the nearest touching blob is the attempted box colour in {np.mean([x["right"] for x in rows]):.2f}')
base = np.mean([P(np.linalg.norm(x['need'])) for x in rows])
print(f'expected success uncorrected {base:.3f} (actual in these attempts {np.mean([x["ok"] for x in rows]):.3f})')
best = []
for ref in ('expert', 'global'):
    for T in (1.0, 2.0, 3.0, 4.0):
        for k in (0.3, 0.5):
            for cap in (1.0, 1.5, 2.5):
                tot = []; fired = 0
                for x in rows:
                    if x[ref] is None:
                        tot.append(P(np.linalg.norm(x['need']))); continue
                    e = np.linalg.lstsq(x['M'], -(x['v'] - x[ref]), rcond=None)[0][:2] * 1.5
                    m = np.linalg.norm(e)
                    c = np.zeros(2)
                    if m > T:
                        c = e / m * min(k * m, cap); fired += 1
                    tot.append(P(np.linalg.norm(c - x['need'])))
                best.append((np.mean(tot) - base, ref, T, k, cap, fired / len(rows)))
best.sort(reverse=True)
for bb in best[:8]:
    print(f'  ref {bb[1]:6s} T {bb[2]:.1f} cm  k {bb[3]:.1f}  cap {bb[4]:.1f} cm: expected success {bb[0]:+.3f}, fires on {bb[5]:.2f} of attempts')
print('  worst:', ' | '.join(f'{bb[1]} T{bb[2]} k{bb[3]} cap{bb[4]}: {bb[0]:+.3f}' for bb in best[-3:]))
