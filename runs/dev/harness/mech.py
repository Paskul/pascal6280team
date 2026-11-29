"""Mechanism readout per run (privileged, analysis only), restricted to the episodes common to all given runs:
grasp success, carries, early slips (drop > 8 cm from the goal within 10 blocks of the lift), late slips, failed
releases near the tower, placements; and the commanded horizontal wrist motion in blocks 0-2 of lifts and during
grasp attempts (to check that a motion rule really acted). usage: mech.py RUN.jsonl [RUN.jsonl ...]"""
import json, os, sys
import numpy as np
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts


def load(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if 'scene' in r and 'events' in r:
            out[(r['scene'], r['sample_seed'])] = r
    return out


runs = [load(p) for p in sys.argv[1:]]
common = set.intersection(*[set(r) for r in runs])
print(f'{len(common)} common episodes')
print(f"{'run':24s} boxes  att  grasp  carries  early-slip  late-slip  rel-fail  place | lift xy b0-2  grasp xy")
for path, run in zip(sys.argv[1:], runs):
    att = ok = carries = early = late = relf = plc = 0
    lxy, gxy = [], []
    boxes = []
    for key in sorted(common):
        r = run[key]
        boxes.append(r['placed'])
        pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
        pv = np.load(pf)
        act, pose = pv['actions'], pv['object_pose']
        gx, gy = r['goal_xy']
        for a in attempts(r):
            if a['artifact']:
                continue
            att += 1; ok += a['ok']
            b0, b1 = a['step'] // 5, min(a['end'] // 5, len(act) - 1)
            if b1 >= b0:
                gxy.append(np.linalg.norm(np.clip(act[b0:b1 + 1, :, :2], -1, 1).sum(1) * 1.5, axis=1).mean())
        ev = r['events']
        for i, e in enumerate(ev):
            if e['event'] not in ('lift', 'regrasp'):
                continue
            o, s0 = e['object'], e['step']
            b0 = s0 // 5
            if b0 + 3 <= len(act):
                lxy.append(np.linalg.norm(np.clip(act[b0:b0 + 3, :, :2], -1, 1).sum(1) * 1.5, axis=1).mean())
            end = next((f for f in ev[i + 1:] if f['object'] == o and f['event'] in ('placement', 'drop')), None)
            if end is None:
                continue
            carries += 1
            if end['event'] == 'placement':
                plc += 1
                continue
            xy = pose[end['step'], o, :2]
            if np.hypot(xy[0] - gx, xy[1] - gy) > .08:
                if (end['step'] - s0) // 5 <= 10:
                    early += 1
                else:
                    late += 1
            else:
                relf += 1
    name = os.path.basename(path).replace('.jsonl', '')
    print(f"{name:24s} {np.mean(boxes):5.2f} {att:4d}  {ok / max(1, att):.2f}   {carries:5d}    {early / max(1, carries):.3f}      {late / max(1, carries):.3f}     {relf / max(1, carries):.3f}   {plc / max(1, carries):.2f} |   {np.mean(lxy):.2f}        {np.mean(gxy):.2f}")
