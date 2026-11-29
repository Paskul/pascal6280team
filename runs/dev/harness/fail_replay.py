"""Replay of the route-B failed-grasp detector (cells/r8d_dev.py fail_move) on episodes saved with frames (analysis only;
privileged labels only to score). Engage: hand centroid below LOW within 6 cm (xy, grasp offset) of a fresh image box.
Fire: hand risen RISE above its lowest point while the box is seen untouched at its start position, 2 blocks in a row.
Scored against real attempts: a fire on box X within 40 blocks after a failed attempt on X = true; otherwise false
(after a successful grasp, or no attempt).  usage: fail_replay.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts
from boxsel import describe, init_boxes, at_start, hand_xyz, fresh_live
from routeA_check import map_objects, g, SEEDS
OFF = np.array([-0.034, 0.006])
c = Counter(); delays = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        i = SEEDS.index(r['scene'])
        pv = np.load(r['privfile']); pose = pv['object_pose']
        fr = np.load(ff)['frames']
        boxes = init_boxes(describe(g['init_frames'][i]))
        mp = map_objects(r, pose[0], boxes); inv = {o: k for k, o in mp.items() if o is not None}
        att = [a for a in attempts(r) if not a['artifact']]
        eng, zmin, n, fires = None, None, 0, []
        for b in range(len(fr)):
            d = describe(fr[b][:128]); h = hand_xyz(d)
            if h is None:
                continue
            if h[2] < .13:
                near = [(np.hypot(*(h[:2] - OFF - bx['xyz'][:2])), k) for k, bx in enumerate(boxes) if fresh_live(at_start(d, bx))]
                near = [x for x in near if x[0] < .06]
                if near:
                    X = min(near)[1]
                    if X != eng:
                        eng, zmin, n = X, h[2], 0
                    zmin = min(zmin, h[2])
                continue
            if eng is None or h[2] <= zmin + .06:
                n = 0
                continue
            st = at_start(d, boxes[eng])
            if 1 not in st:
                if 0 in st and None not in st:
                    eng = None
                n = 0
                continue
            n += 1
            if n >= 2:
                fires.append((b, eng)); eng = None; n = 0
        # score
        for b, X in fires:
            prev = [a for a in att if a['end'] // 5 <= b and inv.get(a['obj']) == X and b - a['end'] // 5 <= 40]
            if prev and not prev[-1]['ok']:
                c['true (after a failed grasp on that box)'] += 1; delays.append(b - prev[-1]['end'] // 5)
            elif prev:
                c['FALSE (after a successful grasp)'] += 1
            else:
                c['FALSE (no attempt on that box)'] += 1
        for a in att:
            if a['ok'] or a['obj'] not in inv:
                continue
            c['failed attempts'] += 1
            if any(X == inv[a['obj']] and 0 <= b - a['end'] // 5 <= 40 for b, X in fires):
                c['failed attempts caught'] += 1
print(dict(c)); print('delay after the failure label (blocks): median', np.median(delays) if delays else None, 'p90', np.percentile(delays, 90) if delays else None)
