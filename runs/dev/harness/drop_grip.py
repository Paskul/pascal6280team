"""Does the grip at lift time predict a drop, within box-size classes? Which fingers carry the force?
Analysis only (privileged logs)."""
import json, os, sys, collections
import numpy as np

rows = []
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if 'scene' not in r or not r.get('privfile') or not os.path.exists(r['privfile']):
            continue
        pv = np.load(r['privfile'])
        force, hc, a = pv['object_hand_normal_force'], pv['object_hand_contacts'], pv['actions']
        ev = r['events']
        for k, e in enumerate(ev):
            if e['event'] != 'lift':
                continue
            o = e['object']
            nxt = [x for x in ev[k + 1:] if x['object'] == o and x['event'] in ('drop', 'placement', 'grasp_attempt', 'lift')]
            if not nxt or nxt[0]['event'] not in ('drop', 'placement'):
                continue
            t0, t1 = e['step'], nxt[0]['step']
            if t1 - t0 < 20:
                continue
            sz = r['objects'][o]['size']
            w = np.s_[t0 + 5:t0 + 15]
            rows.append(dict(drop=nxt[0]['event'] == 'drop', tall=sz[2] > 0.07, wide=sz[0] > 0.055, w=sz[0], h=sz[2],
                             mass=r['objects'][o]['mass'], F=force[w, o].sum(-1).mean(), Fk=force[w, o].mean(0),
                             nf=(force[w, o] > 0.2).sum(-1).mean(), nc=hc[w, o].mean(), dur=t1 - t0))
R = rows
d = np.array([x['drop'] for x in R])
print(f'{len(R)} carries, drop rate {d.mean():.2f}')
for lab, sel in (('tall', lambda x: x['tall']), ('short', lambda x: not x['tall']), ('wide', lambda x: x['wide']),
                 ('narrow', lambda x: not x['wide'])):
    v = [x for x in R if sel(x)]
    print(f'  {lab:6s} n={len(v):3d} drop {np.mean([x["drop"] for x in v]):.2f}')
for (tl, wd) in ((0, 0), (0, 1), (1, 0), (1, 1)):
    v = [x for x in R if x['tall'] == tl and x['wide'] == wd]
    if not v:
        continue
    F = np.array([x['F'] for x in v]); D = np.array([x['drop'] for x in v]); nf = np.array([x['nf'] for x in v])
    q = np.median(F)
    print(f'tall={tl} wide={wd} n={len(v):3d} drop {D.mean():.2f} | grip force at lift: drop carries {np.median(F[D]) if D.any() else np.nan:.1f} '
          f'vs placed {np.median(F[~D]):.1f} | drop rate weak-half {D[F < q].mean():.2f} strong-half {D[F >= q].mean():.2f} | '
          f'fingers in contact: drop {nf[D].mean() if D.any() else np.nan:.2f} placed {nf[~D].mean():.2f}')
Fk = np.array([x['Fk'] for x in R])
print('mean force per contact slot (drop):  ', np.round(Fk[d].mean(0), 1))
print('mean force per contact slot (placed):', np.round(Fk[~d].mean(0), 1))
