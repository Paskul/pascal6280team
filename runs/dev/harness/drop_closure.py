"""Reconstruct the finger joint targets from the logged actions and relate the commanded closure at lift time to
grip force and drops, per box height class. Also: how much closure headroom is left before the joint limits.
Analysis only (privileged logs)."""
import json, os, sys
import numpy as np

L = np.load(sys.argv[1])
low, high, t0, scale = L['low'], L['high'], L['t0'], L['scale']
rows, U = [], []
eps = []
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if 'scene' not in r or not r.get('privfile') or not os.path.exists(r['privfile']):
            continue
        pv = np.load(r['privfile'])
        a = np.clip(pv['actions'].reshape(-1, 25), -1, 1)
        T = np.empty((len(a) + 1, 25)); T[0] = t0
        for k in range(len(a)):
            T[k + 1] = np.clip(T[k] + a[k] * scale, low, high)
        eps.append((r, pv, a, T))
        for e in r['events']:
            if e['event'] == 'lift':
                b = e['step']
                U.append(a[max(b - 30, 0):b, 3:].mean(0))
u = np.mean(U, 0); u /= np.linalg.norm(u)
up = u > 0
for r, pv, a, T in eps:
    force = pv['object_hand_normal_force']
    ev = r['events']
    for k, e in enumerate(ev):
        if e['event'] != 'lift':
            continue
        o = e['object']
        nxt = [x for x in ev[k + 1:] if x['object'] == o and x['event'] in ('drop', 'placement', 'grasp_attempt', 'lift')]
        if not nxt or nxt[0]['event'] not in ('drop', 'placement'):
            continue
        t, t1 = e['step'], nxt[0]['step']
        if t1 - t < 20:
            continue
        fin = T[t + 10, 3:]
        closure = float((fin - t0[3:]) @ u)
        # headroom along u: how far the targets can still move along +u before every joint hits its limit
        room = np.where(u > 0, (high[3:] - fin) / np.maximum(u, 1e-9), (low[3:] - fin) / np.minimum(u, -1e-9))
        at_lim = float(np.mean(np.isclose(fin, np.where(u > 0, high[3:], low[3:]), atol=1e-3)[np.abs(u) > .1]))
        F = force[t + 5:t + 15, o].sum(-1).mean()
        carry_drift = float((T[t1, 3:] - T[t + 10, 3:]) @ u)
        sz = r['objects'][o]['size']
        rows.append(dict(drop=nxt[0]['event'] == 'drop', tall=sz[2] > .07, closure=closure, F=F, at_lim=at_lim,
                         room=float(np.median(room[np.abs(u) > .1])), drift=carry_drift))
print('closing direction u (22 finger joints):', np.round(u, 2))
for tl in (0, 1):
    v = [x for x in rows if x['tall'] == tl]
    D = np.array([x['drop'] for x in v]); C = np.array([x['closure'] for x in v]); F = np.array([x['F'] for x in v])
    q = np.median(C)
    print(f'tall={tl} n={len(v)} drop {D.mean():.2f} | closure at lift: drop {np.median(C[D]):.3f} placed {np.median(C[~D]):.3f} '
          f'| drop rate low-closure half {D[C < q].mean():.2f} high half {D[C >= q].mean():.2f} | corr(closure, force) '
          f'{np.corrcoef(C, F)[0, 1]:+.2f} | joints at limit (|u|>.1): {np.mean([x["at_lim"] for x in v]):.2f} | '
          f'median room along u {np.median([x["room"] for x in v]):.2f} | drift during carry drop {np.median([x["drift"] for x in v if x["drop"]]):+.3f} '
          f'placed {np.median([x["drift"] for x in v if not x["drop"]]):+.3f}')
