"""Route A offline check (analysis only; privileged labels only to SCORE).
Part 1: the reference's box per stage, read from the subgoal frames (image boxes from the init frame, triangulated;
pickup = the subgoal after which the box's start position stays empty; its stage = the cell's image stage of that
subgoal). Scored against ref_order (objects matched to image boxes by projecting their true start position).
Part 2: the box the hand heads for, from the live frames K blocks before each real grasp attempt, scored against the
attempt labels; split by whether the attempted box is the reference's next box (privileged) or another fresh box.
usage: routeA_check.py RESULTS.jsonl [...]   (episodes saved with frames)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts
from boxsel import describe, init_boxes, at_start, ref_pickups, hand_xyz, pickup_stages, fresh_live
from cam import project
from collections import Counter, defaultdict

REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
SEEDS = list(g['seeds'])
ns = {'__name__': 'cell7'}
sys.path.insert(0, REPO)
exec(compile(open(REPO + '/runs/dev/cells/final_F.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
KS = (0, 2, 3, 5, 8, 10, 15)


def map_objects(r, pose0, boxes):
    """image box index -> object index (same colour, nearest projected start position, both views)."""
    out = {}
    for k, b in enumerate(boxes):
        best = None
        for o, ob in enumerate(r['objects']):
            if ob['material'] != b['c']:
                continue
            d = sum(np.hypot(*(project(pose0[o, :3], vi) - np.array(b['px'][vi]))) for vi in range(2))
            if best is None or d < best[0]:
                best = (d, o)
        out[k] = best[1] if best and best[0] < 12 else None
    return out


p1 = Counter()
p2 = defaultdict(lambda: Counter())
dist_hist = defaultdict(list)
n_ep = 0
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        n_ep += 1
        i = SEEDS.index(r['scene']); n = int(g['sub_count'][i])
        init, subs = g['init_frames'][i], g['sub_frames'][i, :n]
        pv = np.load(r['privfile']); pose = pv['object_pose']
        fr = np.load(ff)['frames']
        idesc = describe(init)
        boxes = init_boxes(idesc)
        p1['boxes found ' + str(len(boxes))] += 1
        mp = map_objects(r, pose[0], boxes)
        # ---- part 1: reference stage of each box from the subgoal frames
        a = A.__new__(A)
        a.vzones = a._zones(np.asarray(init))
        ref_stage, ref_hold = a._vision_ref(subs)
        pk = ref_pickups(subs, idesc, boxes)
        stage_img = {k: (ref_stage[j] if j is not None else None) for k, j in enumerate(pk)}
        stage_of = dict(enumerate(pickup_stages(pk)))
        ref = r['ref_order']
        ok_all = ok_img = True
        for k in range(len(boxes)):
            o = mp[k]
            if o is None:
                p1['box not matched to an object'] += 1; ok_all = ok_img = False
                continue
            true_stage = ref.index(o)
            p1['pickup-order stage correct' if stage_of[k] == true_stage else 'pickup-order stage WRONG'] += 1
            p1['image-tower stage correct' if stage_img[k] == true_stage else 'image-tower stage WRONG'] += 1
            ok_all &= stage_of[k] == true_stage
            ok_img &= stage_img[k] == true_stage
        p1['episodes all 4 correct (pickup order)' if ok_all and len(boxes) == 4 else 'episodes not all correct (pickup order)'] += 1
        p1['episodes all 4 correct (image tower)' if ok_img and len(boxes) == 4 else 'episodes not all correct (image tower)'] += 1
        if not ok_all:
            print('  pickup-order miss:', r['scene'], 'pk', pk, 'stages', stage_of, 'true', {k: ref.index(mp[k]) if mp[k] is not None else None for k in mp})
        # ---- part 2: heading box before each real attempt
        nb = len(fr)
        descs = [None] * nb

        def D(b):
            if descs[b] is None:
                descs[b] = describe(fr[b][:128])
            return descs[b]
        inv = {o: k for k, o in mp.items() if o is not None}
        gx, gy = r['goal_xy']
        for at in attempts(r):
            if at['artifact']:
                continue
            o, s0 = at['obj'], at['step']
            if o not in inv:
                continue
            on_tower = [j for j in range(pose.shape[1]) if j != o and np.hypot(pose[s0, j, 0] - gx, pose[s0, j, 1] - gy) < .06]
            nxt = next((j for j in ref if j not in on_tower), None)
            rot = abs(((np.degrees(2 * np.arctan2(pose[s0, o, 6], pose[s0, o, 3])) - np.degrees(2 * np.arctan2(pose[0, o, 6], pose[0, o, 3]))) + 45) % 90 - 45)
            fresh = np.hypot(*(pose[s0, o, :2] - pose[0, o, :2])) < .03 and rot < 5
            if not fresh:
                cls = 'moved/rotated box'
            else:
                cls = 'ref-next fresh' if o == nxt else 'other fresh'
            b0 = s0 // 5
            for K in KS:
                b = b0 - K
                if b < 1:
                    continue
                d = D(b)
                h = hand_xyz(d)
                if h is None:
                    p2[(cls, K)]['no hand'] += 1
                    continue
                # fresh boxes from the images: start position not seen empty in this frame (hidden counts as here)
                cand = [k for k, bx in enumerate(boxes) if fresh_live(at_start(d, bx))]
                if not cand:
                    p2[(cls, K)]['no candidate'] += 1
                    continue
                dist = {k: np.hypot(*(h[:2] - boxes[k]['xyz'][:2])) for k in cand}
                near = min(cand, key=dist.get)
                # extrapolated over 3 blocks of motion
                hp = None
                for back in (3, 2, 1):
                    if b - back >= 0:
                        hp = hand_xyz(D(b - back))
                        if hp is not None:
                            v = (h - hp) / back
                            break
                if hp is None:
                    v = np.zeros(3)
                ex = h[:2] + 3 * v[:2]
                near_ex = min(cand, key=lambda k: np.hypot(*(ex - boxes[k]['xyz'][:2])))
                p2[(cls, K)]['n'] += 1
                p2[(cls, K)]['near ok'] += near == inv[o]
                p2[(cls, K)]['extrap ok'] += near_ex == inv[o]
                p2[(cls, K)]['target in cand'] += inv[o] in cand
                dist_hist[(cls, K)].append(np.hypot(*(h[:2] - pose[s0, o, :2])))
print(f'{n_ep} episodes')
print('PART 1 (reference box per stage from the subgoal frames):')
for k in sorted(p1): print(f'  {k:45s} {p1[k]}')
print('PART 2 (heading box K blocks before the attempt; hand xy vs image box slots):')
for cls in ('ref-next fresh', 'other fresh', 'moved/rotated box'):
    for K in KS:
        c = p2[(cls, K)]
        if not c['n']:
            continue
        print(f'  {cls:18s} K={K:2d} n={c["n"]:3d} nearest {c["near ok"] / c["n"]:.2f} extrap {c["extrap ok"] / c["n"]:.2f} '
              f'target-in-cand {c["target in cand"] / c["n"]:.2f} hand-box xy dist med {np.median(dist_hist[(cls, K)]) * 100:.1f} cm'
              f' | no hand {c["no hand"]} no cand {c["no candidate"]}')
