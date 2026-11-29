"""Like align_pixels.py, but the 'ideal' hand-minus-box vector comes from the reference subgoal images (training-free):
the first subgoal frame where the reference holds a box of the attempted box's colour (its blob touches the hand and
has left its start position). Analysis only.  usage: align_ref.py RESULTS.jsonl [...]"""
import json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attempts import attempts
from align_pixels import feats, hsv, HUES, IDEAL

_g = np.load('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz')
SEEDS, COUNT = list(_g['seeds']), _g['sub_count']
SUB, INIT = _g['sub_frames'], _g['init_frames']   # read once


def blob_centres(view, colour):
    h, s, v = hsv(view)
    lo, hi = HUES[colour]
    lab, n = ndimage.label((h > lo) & (h < hi) & (s > .45) & (v > .35))
    out = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(ys) >= 8:
            out.append(np.array([ys.mean(), xs.mean()]))
    return out


def ref_vectors(scene, colour):
    i = SEEDS.index(scene); n = int(COUNT[i])
    init = INIT[i]
    starts = [blob_centres(init[:, :128], colour), blob_centres(init[:, 128:], colour)]
    vecs = []
    for j in range(n):
        f = SUB[i, j]
        fv = []
        for vi, view in enumerate((f[:, :128], f[:, 128:])):
            v = feats(view, colour)
            if v is None:
                break
            h, s, val = hsv(view)
            hand = (s < .18) & (val > .55)
            hy, hx = np.nonzero(hand)
            box = np.array([hy.mean(), hx.mean()]) - v
            moved = min((np.linalg.norm(box - c) for c in starts[vi]), default=99) > 6
            if not moved:
                break
            fv.append(v)
        if len(fv) == 2:
            vecs.append(np.concatenate(fv))
    return vecs


rows = []
for path in sys.argv[1:]:
    for l in open(path):
        r = json.loads(l)
        if 'scene' not in r:
            continue
        ff = r['privfile'].replace('.npz', '.frames.npz')
        if not os.path.exists(ff):
            continue
        pv, fr = np.load(r['privfile']), np.load(ff)['frames']
        cache = {}
        for a in attempts(r):
            if a['artifact']:
                continue
            o, s0 = a['obj'], a['step']; b = min(s0 // 5, len(fr) - 1)
            colour = r['objects'][o]['material']
            if colour not in cache:
                cache[colour] = ref_vectors(r['scene'], colour)
            refs = cache[colour]
            img = fr[b][:128]
            f1, f2 = feats(img[:, :128], colour), feats(img[:, 128:], colour)
            if f1 is None or f2 is None or not refs:
                continue
            live = np.concatenate([f1, f2])
            pix = float(np.linalg.norm(live - refs[0]))
            tall = r['objects'][o]['size'][2] > .07
            dev = float(np.linalg.norm(pv['hand'][b, :2] - pv['object_pose'][s0, o, :2] - IDEAL[tall]))
            rows.append((a['ok'], dev, pix))
R = np.array(rows); ok = R[:, 0] == 1
print(f'{len(R)} attempts with a reference holding frame, success {ok.mean():.2f}')
print(f'pixel deviation from the reference holding frame: ok median {np.median(R[ok, 2]):.1f} px, fail {np.median(R[~ok, 2]):.1f} px')
rk = lambda x: np.argsort(np.argsort(x))
print(f'Spearman(pixel deviation, true misalignment) = {np.corrcoef(rk(R[:, 2]), rk(R[:, 1]))[0, 1]:+.2f}')
q = np.median(R[:, 2])
print(f'success when below median {ok[R[:, 2] < q].mean():.2f}, above {ok[R[:, 2] >= q].mean():.2f}')
