"""Online closing direction (mean raw finger command over the 8 blocks before lift+10) vs the population
direction; slope of grip force vs commanded closure (short / tall boxes). Analysis only."""
import json, os, sys
import numpy as np
L = np.load(sys.argv[1]); low, high, t0, scale = L['low'], L['high'], L['t0'], L['scale']
eps, U = [], []
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if 'scene' not in r or not r.get('privfile') or not os.path.exists(r['privfile']): continue
        pv = np.load(r['privfile']); a = np.clip(pv['actions'].reshape(-1, 25), -1, 1)
        T = np.empty((len(a) + 1, 25)); T[0] = t0
        for k in range(len(a)): T[k + 1] = np.clip(T[k] + a[k] * scale, low, high)
        eps.append((r, pv, a, T))
        U += [a[max(e['step'] - 30, 0):e['step'], 3:].mean(0) for e in r['events'] if e['event'] == 'lift']
u = np.mean(U, 0); u /= np.linalg.norm(u)
cos, mag, X, Y, TL = [], [], [], [], []
for r, pv, a, T in eps:
    F = pv['object_hand_normal_force']
    for e in r['events']:
        if e['event'] != 'lift': continue
        t, o = e['step'], e['object']
        if t + 15 >= len(a): continue
        m = a[max(t + 10 - 40, 0):t + 10, 3:].mean(0)
        mag.append(np.linalg.norm(m)); cos.append(m @ u / (np.linalg.norm(m) + 1e-9))
        X.append((T[t + 10, 3:] - t0[3:]) @ u); Y.append(F[t + 5:t + 15, o].sum(-1).mean())
        TL.append(r['objects'][o]['size'][2] > .07)
cos, mag, X, Y, TL = map(np.array, (cos, mag, X, Y, TL))
print(f'online direction: cos with population u median {np.median(cos):.2f} (10th pct {np.percentile(cos, 10):.2f}); |mean cmd| median {np.median(mag):.3f}')
for tl in (0, 1):
    s = TL == tl; p = np.polyfit(X[s], Y[s], 1)
    print(f'tall={tl}: grip force ~ {p[0]:.0f} N per rad of closure along u (n={s.sum()}), closure sd {X[s].std():.3f}, force sd {Y[s].std():.1f}')
