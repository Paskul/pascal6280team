"""Route 2: expected placement-rate change of a damped placement correction (analysis only; privileged labels only
to SCORE). P(placement | offset) from the final_F controls. On episodes saved with frames, BACK blocks before each
release onto a tower: v = hand centroid - remembered tower top (both views); the in-episode pixel-per-command map M;
est = -M^+ (v - v_ref) (cm). References:
  expert : the expert's own hand minus its remembered tower top, in the last subgoal frame before its release onto a
           tower of the same height (stage from the agent's vision reference); training-free, per scene
  self   : median v at this episode's earlier successful releases onto a tower
  global : leave-one-episode-out median v at successful releases (a calibration constant; reference only)
Policy: if |est| > T apply c = min(k |est|, cap) along est; new offset = |c - need|.
usage: place_policy_eval.py FRAMES.jsonl [...]"""
import json, os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO)
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7n_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
BACK = int(os.environ.get('BACK', 2))
ag = A(DEV + '/ckpt/df-smwm-c1-sigma04.pt', 'cuda', candidates=16, generate=16, execute=1, tau=0.25,
       escape="home", phase_sync=True, phase_source="vision", phase_mode="behind", inv_penalty=1.0, coherence=1.0)


def top_centroid(tm):
    ys, xs = np.nonzero(tm)
    if len(ys) < 6:
        return None
    sel = ys <= ys.min() + 3
    return np.array([ys[sel].mean(), xs[sel].mean()])


def tower_tops(frames):
    """Per frame: remembered tower-top centroid per view (from the last frame where the hand was clear), hand centroid."""
    mem = [None, None]; out = []
    for f in frames:
        masks = []
        h, clear = ag._tower_height(f, masks)
        if clear and len(masks) == 2:
            for i in range(2):
                c = top_centroid(masks[i][0])
                if c is not None:
                    mem[i] = c
        out.append(([None if m is None else m.copy() for m in mem], ag._sv_hand(f)))
    return out


# 1) placement vs offset in the controls
po = []
for p in ('r6_E_coh10_s1', 'r6_E_coh10_s0b', 'r6_E_coh10_s0a'):
    for l in open(f'{DEV}/results/{p}.jsonl'):
        r = json.loads(l)
        if 'scene' not in r or 'events' not in r:
            continue
        pv = np.load(r['privfile']); pose, bounds = pv['object_pose'], pv['object_bounds']
        gx, gy = r['goal_xy']
        for e in r['events']:
            if e['event'] not in ('placement', 'drop'):
                continue
            o, s1 = e['object'], e['step']
            if np.hypot(pose[s1, o, 0] - gx, pose[s1, o, 1] - gy) > .08:
                continue
            st = max(0, s1 - 5 * BACK)
            others = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[st, j, 0] - gx, pose[st, j, 1] - gy) < .06]
            if others:
                top = max(others, key=lambda j: bounds[st, j, 1, 2])
                po.append((np.linalg.norm(pose[st, o, :2] - pose[st, top, :2]) * 100, e['event'] == 'placement'))
PO = np.array(po)
edges = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 4, 100])
pp = np.array([PO[(PO[:, 0] >= lo) & (PO[:, 0] < hi), 1].mean() for lo, hi in zip(edges[:-1], edges[1:])])
print('P(placement | offset cm, BACK blocks before release):', ' '.join(f'[{lo:g},{hi:g}) {p:.2f}' for lo, hi, p in zip(edges[:-1], edges[1:], pp)))
P = lambda d: pp[np.clip(np.searchsorted(edges, d, side='right') - 1, 0, len(pp) - 1)]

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
        pose, bounds, act = pv['object_pose'], pv['object_bounds'], pv['actions']
        i = seeds.index(r['scene']); n = int(g['sub_count'][i])
        ag.reset(g['sub_frames'][i, :n], g['init_frames'][i], seed=r['scene'])
        stage, hold = ag._ref_phases()
        # expert references per stack height n: last subgoal frame with stage n before the count goes up
        ex = tower_tops([np.asarray(f) for f in g['sub_frames'][i, :n]])
        vref_exp = {}
        for j in range(len(stage) - 1):
            if stage[j + 1] > stage[j] and stage[j] >= 1:
                mm, hc = ex[j]
                if hc is not None and mm[0] is not None and mm[1] is not None:
                    vref_exp[stage[j]] = np.concatenate([hc[:2] - mm[0], hc[2:] - mm[1]])
        live = tower_tops([fr[b][:128] for b in range(len(fr))])
        hp = [x[1] for x in live]
        gx, gy = r['goal_xy']
        prev_ok = []
        evs = sorted([e for e in r['events'] if e['event'] in ('placement', 'drop')], key=lambda e: e['step'])
        for e in evs:
            o, s1 = e['object'], e['step']
            if np.hypot(pose[s1, o, 0] - gx, pose[s1, o, 1] - gy) > .08:
                continue
            b = s1 // 5 - BACK
            if b < 25:
                continue
            st = 5 * b
            others = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[st, j, 0] - gx, pose[st, j, 1] - gy) < .06]
            if not others:
                continue
            top = max(others, key=lambda j: bounds[st, j, 1, 2])
            need = -(pose[st, o, :2] - pose[st, top, :2]) * 100
            mm, hc = live[b]
            if hc is None or mm[0] is None or mm[1] is None:
                continue
            v = np.concatenate([hc[:2] - mm[0], hc[2:] - mm[1]])
            pairs = []
            for k in range(max(1, b - 80), b):
                if hp[k] is None or hp[k - 1] is None:
                    continue
                w = np.clip(act[k - 1, :, :3], -1, 1).sum(0); dd = hp[k] - hp[k - 1]
                if np.abs(w).sum() > 0.05 and np.abs(dd).max() < 15:
                    pairs.append((w, dd))
            if len(pairs) < 20:
                continue
            W = np.stack([q[0] for q in pairs]); Dm = np.stack([q[1] for q in pairs])
            M = np.linalg.solve(W.T @ W + 0.5 * np.eye(3), W.T @ Dm).T
            nstack = len(others)
            rows.append(dict(ep=r['scene'], ok=e['event'] == 'placement', v=v, M=M, need=need,
                             expert=vref_exp.get(nstack), self=np.median(np.stack(prev_ok), 0) if prev_ok else None))
            if e['event'] == 'placement':
                prev_ok.append(v)
for rw in rows:
    oth = [x['v'] for x in rows if x['ok'] and x['ep'] != rw['ep']]
    rw['global'] = np.median(np.stack(oth), 0)
base = np.mean([P(np.linalg.norm(x['need'])) for x in rows])
print(f'{len(rows)} releases onto a tower (BACK={BACK}); expected placement uncorrected {base:.3f} (actual {np.mean([x["ok"] for x in rows]):.3f}); '
      f'expert reference available for {np.mean([x["expert"] is not None for x in rows]):.2f}, self for {np.mean([x["self"] is not None for x in rows]):.2f}')
res = []
for ref in ('expert', 'self', 'global'):
    E, N = [], []
    for x in rows:
        if x[ref] is None:
            continue
        E.append(np.linalg.lstsq(x['M'], -(x['v'] - x[ref]), rcond=None)[0][:2] * 1.5); N.append(x['need'])
    if not E:
        continue
    E, N = np.array(E), np.array(N)
    cos = (E * N).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(N, axis=1) + 1e-9)
    big = np.linalg.norm(N, axis=1) > 1.5
    print(f'  ref {ref:6s} n={len(E):3d}: cos median {np.median(cos):+.2f}; |need|>1.5 cm n={big.sum()}: cos median {np.median(cos[big]) if big.any() else float("nan"):+.2f}; est median {np.median(np.linalg.norm(E, axis=1)):.1f} cm vs need {np.median(np.linalg.norm(N, axis=1)):.1f}')
    for T in (0.5, 1.0, 1.5, 2.0):
        for k in (0.5, 0.8, 1.0):
            for cap in (1.5, 3.0):
                tot = []
                for x in rows:
                    if x[ref] is None:
                        tot.append(P(np.linalg.norm(x['need']))); continue
                    e = np.linalg.lstsq(x['M'], -(x['v'] - x[ref]), rcond=None)[0][:2] * 1.5
                    m = np.linalg.norm(e); c = e / m * min(k * m, cap) if m > T else np.zeros(2)
                    tot.append(P(np.linalg.norm(c - x['need'])))
                res.append((np.mean(tot) - base, ref, T, k, cap))
res.sort(reverse=True)
for x in res[:6]:
    print(f'  best: ref {x[1]:6s} T {x[2]} k {x[3]} cap {x[4]}: expected placement {x[0]:+.3f}')
for ref in ('expert', 'self'):
    rr = [x for x in res if x[1] == ref]
    if rr:
        print(f'  best {ref}: {rr[0][0]:+.3f} (T {rr[0][2]} k {rr[0][3]} cap {rr[0][4]}); worst {ref}: {rr[-1][0]:+.3f}')
