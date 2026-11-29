"""Replay the grip_xy trigger (cells/r7g_dev.py) on episodes saved with frames (analysis only): blocks whose executed
finger command closes (> CLOSE) while a box touches the hand; how many fall inside real grasp attempts.
usage: gx_replay.py RESULTS.jsonl"""
import json, os, sys
import numpy as np
REPO = '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project'
DEV = REPO + '/runs/dev'
sys.path.insert(0, REPO); sys.path.insert(0, DEV + '/harness')
from attempts import attempts
ns = {'__name__': 'cell7'}
exec(compile(open(DEV + '/cells/r7g_dev.py').read(), 'cell7', 'exec'), ns)
A = ns['GoalPlanningAgent']
CL = float(os.environ.get('CLOSE', 1.0))


class Dummy:
    _hsv = staticmethod(A._hsv)
    _HUES = A._HUES
    _al_view = A._al_view
    _lx_touch = A._lx_touch


d = Dummy()
fired = inside = blocks = att_n = att_cov = 0
ok_cov, fail_cov, n_ok, n_fail = 0, 0, 0, 0
xy_in = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'scene' not in r:
        continue
    pf = r['privfile'] if os.path.isabs(r['privfile']) else os.path.join(DEV, r['privfile'])
    ff = pf.replace('.npz', '.frames.npz')
    if not os.path.exists(ff):
        continue
    pv, fr = np.load(pf), np.load(ff)['frames']
    act = pv['actions']
    fc = (np.clip(act[:, :, 3:], -1, 1) @ A._SQ_U).sum(1)
    att = [a for a in attempts(r) if not a['artifact']]
    win = set()
    for a in att:
        win |= set(range(a['step'] // 5 - 3, a['end'] // 5 + 2))
    fb = set()
    for b in range(min(len(act), len(fr))):
        if fc[b] > CL and d._lx_touch(fr[b][:128]):
            fb.add(b)
            xy_in.append(np.linalg.norm(np.clip(act[b, :, :2], -1, 1).sum(0) * 1.5))
    fired += len(fb); inside += len(fb & win); blocks += len(act)
    for a in att:
        w = set(range(a['step'] // 5 - 3, a['end'] // 5 + 2))
        hit = bool(fb & w)
        att_n += 1; att_cov += hit
        if a['ok']:
            n_ok += 1; ok_cov += hit
        else:
            n_fail += 1; fail_cov += hit
print(f'closing>{CL} with a box touching: {fired} blocks ({fired / max(1, blocks):.3f} of all), {inside} inside attempt windows; '
      f'attempts covered {att_cov}/{att_n} (ok {ok_cov}/{n_ok}, failed {fail_cov}/{n_fail}); commanded |xy| on fired blocks median {np.median(xy_in):.2f} cm/blk')
