"""Route 3 post-mortem (analysis only): after each forced 'rot-fail' escape, which box does the agent attempt
next, is it rotated, does it succeed, and what did the control (identical up to the trigger) do instead?
Usage: rot_escape_after.py ARM.jsonl CONTROL.jsonl"""
import json, os, sys
import numpy as np
DEV = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if 'scene' in r and 'events' in r:
            out[(r['scene'], r['sample_seed'])] = r
    return out


def rot(pose, t, o):
    return abs((yaw(pose[t, o, 3:]) - yaw(pose[0, o, 3:]) + 45) % 90 - 45)


def moved(pose, t, o):
    return np.hypot(*(pose[t, o, :2] - pose[0, o, :2])) > .03


def nxt(r, pose, t0, gx, gy):
    """first real attempt starting after step t0 (box not on the tower)"""
    for a in attempts(r):
        if a['artifact'] or a['step'] < t0:
            continue
        o = a['obj']
        if np.hypot(pose[a['step'], o, 0] - gx, pose[a['step'], o, 1] - gy) < .06:
            continue
        return a
    return None


arm, ctl = load(sys.argv[1]), load(sys.argv[2])
rows = []
for key, r in arm.items():
    fires = [t['k'] for t in r['trace'] if t.get('why') == 'rot-fail']
    if not fires or key not in ctl:
        continue
    c = ctl[key]
    pv = np.load(os.path.join(DEV, r['privfile']) if not os.path.isabs(r['privfile']) else r['privfile'])
    pc = np.load(os.path.join(DEV, c['privfile']) if not os.path.isabs(c['privfile']) else c['privfile'])
    P, Pc = pv['object_pose'], pc['object_pose']
    gx, gy = r['goal_xy']
    k = fires[0]
    t = k * 5
    fail = [a for a in attempts(r) if not a['artifact'] and a['step'] < t and not a['ok']]
    of = fail[-1]['obj'] if fail else None
    na = nxt(r, P, t + 1, gx, gy)
    nc = nxt(c, Pc, t + 1, gx, gy)
    def desc(a, pose, rr):
        if a is None:
            return None
        o = a['obj']
        return dict(same=o == of, ok=a['ok'], rot=rot(pose, a['step'], o), moved=moved(pose, a['step'], o),
                    tall=rr['objects'][o]['size'][2] > .07, gap=a['step'] - t)
    pa = sum(1 for e in r['events'] if e['event'] == 'placement' and e['step'] > t)
    pcn = sum(1 for e in c['events'] if e['event'] == 'placement' and e['step'] > t)
    rows.append(dict(scene=key[0], fail_rot=rot(P, t, of) if of is not None else None, arm=desc(na, P, r),
                     ctl=desc(nc, Pc, c), d_final=r['placed'] - c['placed'], pl_after=(pa, pcn)))

print(f'{len(rows)} episodes with a forced rot-fail escape (first firing only)')
fr = [x['fail_rot'] for x in rows if x['fail_rot'] is not None]
print(f'  the failed box at the trigger: rotated >= 5 deg in {np.mean([f >= 5 for f in fr]):.2f} (median {np.median(fr):.1f} deg)')
for side in ('arm', 'ctl'):
    nx = [x[side] for x in rows if x[side] is not None]
    print(f'  {side}: next attempt exists {len(nx)}/{len(rows)}; same box {np.mean([a["same"] for a in nx]):.2f}; '
          f'next box rotated>=5 {np.mean([a["rot"] >= 5 for a in nx]):.2f}; moved {np.mean([a["moved"] for a in nx]):.2f}; '
          f'tall {np.mean([a["tall"] for a in nx]):.2f}; success {np.mean([a["ok"] for a in nx]):.2f}; '
          f'median gap {np.median([a["gap"] for a in nx]):.0f} steps')
    for cond in (True, False):
        s = [a for a in nx if a['same'] == cond]
        if s:
            print(f'      same box={cond}: n={len(s)} success {np.mean([a["ok"] for a in s]):.2f}, rotated {np.mean([a["rot"] >= 5 for a in s]):.2f}')
print(f'  placements after the trigger: arm {sum(x["pl_after"][0] for x in rows)}, control {sum(x["pl_after"][1] for x in rows)}; '
      f'final boxes diff {np.mean([x["d_final"] for x in rows]):+.2f} per firing episode')
