"""Route A: where is final_F's subgoal index at real grasp attempts, relative to the attempted box's reference pickup
subgoal (image pickup, boxsel.ref_pickups)? And how often is the hand dwelling low over a fresh non-target box
(false-trigger risk)? Analysis only (privileged labels to score).  usage: routeA_index.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts
from boxsel import describe, init_boxes, at_start, ref_pickups, hand_xyz, pickup_stages, fresh_live
from routeA_check import map_objects, g, SEEDS, A

rel = defaultdict(list)
dwell = Counter()
zs = defaultdict(list)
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
        pk = ref_pickups(subs, idesc, boxes); stg = pickup_stages(pk)
        idx = r['timeline']['index']
        ref = r['ref_order']; gx, gy = r['goal_xy']
        for at in attempts(r):
            if at['artifact'] or at['obj'] not in inv:
                continue
            o, s0 = at['obj'], at['step']; b0 = s0 // 5
            on_tower = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[s0, j, 0] - gx, pose[s0, j, 1] - gy) < .06]
            nxt = next((j for j in ref if j not in on_tower), None)
            fresh = np.hypot(*(pose[s0, o, :2] - pose[0, o, :2])) < .03
            if not fresh:
                continue
            cls = 'ref-next' if o == nxt else 'other'
            k = inv[o]
            if pk[k] is None:
                continue
            for K in (0, 8):
                if b0 - K >= 0:
                    rel[(cls, K)].append(idx[b0 - K] - pk[k])
            # hand height above table at K=0..8 (triangulated)
            for K in (0, 4, 8, 12):
                if b0 - K >= 0:
                    h = hand_xyz(describe(fr[b0 - K][:128]))
                    if h is not None:
                        zs[K].append(h[2])
        # false-trigger scan: every 2nd block, hand within 6 cm xy of a fresh image box and low (z < Z) -> which box,
        # and is the next real attempt (within 20 blocks) on that box?
        att = [(a['step'] // 5, a['obj']) for a in attempts(r) if not a['artifact']]
        for b in range(0, len(fr), 2):
            d = describe(fr[b][:128])
            h = hand_xyz(d)
            if h is None:
                continue
            cand = [k for k, bx in enumerate(boxes) if fresh_live(at_start(d, bx))]
            near = [k for k in cand if np.hypot(*(h[:2] - boxes[k]['xyz'][:2])) < .06]
            if not near:
                continue
            k = near[0]
            nxt_att = next(((bb, oo) for bb, oo in att if bb >= b), None)
            for Z in (.12, .16, .20, 1.0):
                if h[2] < Z:
                    hit = nxt_att is not None and nxt_att[0] - b <= 20 and inv.get(nxt_att[1]) == k
                    dwell[(Z, 'hit' if hit else 'miss')] += 1
for key in sorted(rel):
    v = np.array(rel[key])
    print(key, 'n', len(v), 'index - pickup subgoal: median', np.median(v), 'quartiles', np.percentile(v, [25, 75]), Counter(v.tolist()).most_common(6))
for K in sorted(zs):
    print('hand z at K', K, 'median', np.median(zs[K]).round(3), 'p10/p90', np.percentile(zs[K], [10, 90]).round(3))
for Z in (.12, .16, .20, 1.0):
    h, m = dwell[(Z, 'hit')], dwell[(Z, 'miss')]
    print(f'hand within 6 cm xy of a fresh box, z < {Z}: {h + m} samples, next attempt within 20 blocks on that box {h / max(1, h + m):.2f}')
