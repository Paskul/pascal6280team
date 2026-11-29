"""Route A trigger replay (analysis only; privileged labels only to score). For each episode saved with frames, compute
per block from the images: triangulated hand, fresh image boxes, the box the hand hovers over (xy within R of the box +
grasp offset), descending (z dropped > DZ over 2 blocks) and below ZMAX. A fire = N consecutive blocks on the same box
X while X is not the box of the active index window [pk-WA, pk+WC] (final_F's logged index). Scored: fire is 'true' if
the next real attempt starting within 15 blocks is on X; coverage = other-fresh attempts preceded by a true fire 3-15
blocks before. Also prints the hand-centroid-minus-box offset at successful ref-next attempts (K=0, K=4).
usage: routeA_trigger.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts
from boxsel import describe, init_boxes, at_start, ref_pickups, hand_xyz, pickup_stages, fresh_live
from routeA_check import map_objects, g, SEEDS

eps = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        i = SEEDS.index(r['scene']); n = int(g['sub_count'][i])
        init, subs = g['init_frames'][i], g['sub_frames'][i, :n]
        pv = np.load(r['privfile']); pose = pv['object_pose']
        fr = np.load(ff)['frames']
        idesc = describe(init); boxes = init_boxes(idesc)
        mp = map_objects(r, pose[0], boxes); inv = {o: k for k, o in mp.items() if o is not None}
        pk = ref_pickups(subs, idesc, boxes)
        H, FR = [], []
        for b in range(len(fr)):
            d = describe(fr[b][:128])
            h = hand_xyz(d)
            H.append(h if h is not None else np.full(3, np.nan))
            FR.append([fresh_live(at_start(d, bx)) for bx in boxes])
        eps.append(dict(r=r, boxes=boxes, inv=inv, pk=pk, H=np.array(H), FR=np.array(FR), pose=pose))
print(len(eps), 'episodes loaded')
# grasp offset
offs = defaultdict(list)
for e in eps:
    r, pose, inv = e['r'], e['pose'], e['inv']
    gx, gy = r['goal_xy']
    for at in attempts(r):
        if at['artifact'] or not at['ok'] or at['obj'] not in inv:
            continue
        o, b0 = at['obj'], at['step'] // 5
        if np.hypot(*(pose[at['step'], o, :2] - pose[0, o, :2])) > .03:
            continue
        for K in (0, 4, 8):
            if b0 - K >= 0 and np.isfinite(e['H'][b0 - K]).all():
                offs[K].append(e['H'][b0 - K] - e['boxes'][inv[o]]['xyz'])
for K in sorted(offs):
    O = np.array(offs[K])
    print(f'hand centroid - box at K={K}: median {np.median(O, 0).round(3)}  IQR x {np.percentile(O[:, 0], [25, 75]).round(3)} y {np.percentile(O[:, 1], [25, 75]).round(3)}')
OFF = np.median(np.array(offs[4]), 0)[:2]


def replay(R=.05, ZMAX=.24, DZ=.01, N=2, WA=2, WC=2, use_off=True):
    fires = Counter(); cover = Counter()
    for e in eps:
        r, H, FR, boxes, pk, inv = e['r'], e['H'], e['FR'], e['boxes'], e['pk'], e['inv']
        idx = r['timeline']['index']
        att = [(a['step'] // 5, a['obj'], a) for a in attempts(r) if not a['artifact']]
        run_box, run_n, fired_at = None, 0, []
        for b in range(2, len(H)):
            h = H[b]
            X = None
            if np.isfinite(h).all() and h[2] < ZMAX and (DZ is None or (np.isfinite(H[b - 2]).all() and H[b - 2][2] - h[2] > DZ)):
                q = h[:2] - (OFF if use_off else 0)
                near = [(np.hypot(*(q - boxes[k]['xyz'][:2])), k) for k in range(len(boxes)) if FR[b][k]]
                near = [x for x in near if x[0] < R]
                if near:
                    X = min(near)[1]
            run_n = run_n + 1 if (X is not None and X == run_box) else (1 if X is not None else 0)
            run_box = X
            if X is None or run_n != N or pk[X] is None:
                continue
            m = idx[b]
            if pk[X] - WA <= m <= pk[X] + WC:
                fires['in window (no retarget)'] += 1
                continue
            nxt = next(((bb, oo) for bb, oo, _ in att if b - 1 <= bb <= b + 15), None)
            ok = nxt is not None and inv.get(nxt[1]) == X
            fires['retarget true' if ok else 'retarget FALSE'] += 1
            fired_at.append((b, X, ok))
        gx, gy = r['goal_xy']; pose = e['pose']; ref = r['ref_order']
        for bb, o, a in att:
            if o not in inv:
                continue
            on_tower = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[a['step'], j, 0] - gx, pose[a['step'], j, 1] - gy) < .06]
            nxt = next((j for j in ref if j not in on_tower), None)
            if np.hypot(*(pose[a['step'], o, :2] - pose[0, o, :2])) > .03 or o == nxt:
                continue
            cover['other-fresh attempts'] += 1
            m = idx[bb]
            if pk[inv[o]] is not None and pk[inv[o]] - WA <= m <= pk[inv[o]] + WC:
                cover['already in window'] += 1
            elif any(X == inv[o] and ok and 1 <= bb - fb <= 15 for fb, X, ok in fired_at):
                cover['covered by a true fire'] += 1
    return fires, cover


for kw in (dict(), dict(DZ=None), dict(DZ=None, ZMAX=1.0), dict(R=.04), dict(R=.07), dict(N=3), dict(N=1), dict(ZMAX=.20),
           dict(DZ=.02), dict(use_off=False), dict(WA=1, WC=1), dict(WA=3, WC=3)):
    f, c = replay(**kw)
    tf, ff = f['retarget true'], f['retarget FALSE']
    print(f'{str(kw):32s} retarget fires {tf + ff:3d} (true {tf / max(1, tf + ff):.2f}) in-window {f["in window (no retarget)"]:3d} | '
          f'other-fresh attempts {c["other-fresh attempts"]}: covered {c["covered by a true fire"]} already-in-window {c["already in window"]}')
