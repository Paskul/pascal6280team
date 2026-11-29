"""Route 3 offline check (analysis only): right after each real failed grasp (end + 3 blocks), is the failed box's
rotation visible? Per view: the box's blob (same colour, nearest its init blob) vs its init blob: principal-axis
angle change (deg, mod 180) and |log| change of the height/width ratio. True rotation from the privileged pose.
usage: rot_after_fail.py FRAMES.jsonl [...]"""
import json, os, sys
import numpy as np
from scipy import ndimage
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, DEV + '/harness')
from attempts import attempts
g = np.load(REPO + '/dataset/goals/scripted-val300-every80/goals.npz')
seeds = list(g['seeds'])
HUES = {'orange': (10, 45), 'blue': (195, 225), 'purple': (265, 300)}


def hsv(img):
    x = img.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, gg, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, (gg - b) / d % 6, np.where(mx == gg, (b - r) / d + 2, (r - gg) / d + 4)) * 60
    return h, d / (mx + 1e-6), mx


def blobs(view, colour):
    h, s, v = hsv(view)
    lo, hi = HUES[colour]
    lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (v > .35))
    out = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(ys) < 12:
            continue
        c = np.cov(np.stack([xs, ys]).astype(float))
        ev, evec = np.linalg.eigh(c)
        ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180
        out.append((ys.mean(), xs.mean(), ang, (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)))
    return out


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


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
        pose = pv['object_pose']
        init = np.asarray(g['init_frames'][seeds.index(r['scene'])])
        for a in attempts(r):
            if a['artifact'] or a['ok']:
                continue
            o = a['obj']; col = r['objects'][o]['material']
            b = min(a['end'] // 5 + 3, len(fr) - 1); s = 5 * b
            true = abs((yaw(pose[s, o, 3:]) - yaw(pose[0, o, 3:]) + 45) % 90 - 45)
            feats = []
            for vi in range(2):
                ib = blobs(init[:, vi * 128:(vi + 1) * 128], col)
                cb = blobs(fr[b][:128][:, vi * 128:(vi + 1) * 128], col)
                if not ib or not cb:
                    feats = None; break
                _, c, i0 = min(((np.hypot(c[0] - i[0], c[1] - i[1]), c, i) for c in cb for i in ib), key=lambda t: t[0])
                feats += [abs((c[2] - i0[2] + 90) % 180 - 90), abs(np.log(c[3] / i0[3]))]
            if feats is not None:
                rows.append((true, *feats))
R = np.array(rows, float)
rot = R[:, 0] >= 5; big = R[:, 0] >= 10
print(f'{len(R)} failed grasps measured; true rotation >= 5 deg in {rot.mean():.2f}, >= 10 deg in {big.mean():.2f}')
for j, nm in ((1, 'v1 d-angle'), (2, 'v1 |dlog h/w|'), (3, 'v2 d-angle'), (4, 'v2 |dlog h/w|')):
    print(f'  {nm:14s} rotated>=5: med {np.median(R[rot, j]):6.2f} | not rotated: med {np.median(R[~rot, j]):6.2f}')
for ta in (15, 20, 25, 30):
    det = (R[:, 1] > ta) | (R[:, 3] > ta)
    det2 = (R[:, 1] > ta) & (R[:, 3] > ta)
    print(f'  angle change > {ta} deg in either view: flags {det[rot].mean():.2f} of rotated>=5, {det[~rot].mean():.2f} of unrotated | in both views: {det2[rot].mean():.2f} / {det2[~rot].mean():.2f}')
