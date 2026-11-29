"""Finger-command consistency before grasp attempts: plan vs no-plan, success vs failure."""
import json, sys, os, numpy as np, collections
def load(f):
    out=[]
    for l in open(f):
        r=json.loads(l)
        if not r.get('privfile') or not os.path.exists(r['privfile']): continue
        a=np.load(r['privfile'])['actions']            # (blocks, 5, 25)
        out.append((r, a))
    return out
runs={f: load(f) for f in sys.argv[1:]}
# closing direction from all runs: mean finger command in the 6 blocks before successful lifts
U=[]
for f,rs in runs.items():
    for r,a in rs:
        for e in r['events']:
            if e['event']=='lift':
                b=e['step']//5; U.append(a[max(b-6,0):b, :, 3:].mean((0,1)))
u=np.mean(U,0); u/=np.linalg.norm(u)
print('closing dir norm-check', np.round(u[:6],2))
for f,rs in runs.items():
    st=collections.defaultdict(list)
    for r,a in rs:
        s=(a[:, :, 3:]@u).mean(1)                       # per-block closing command
        ev=r['events']
        for k,e in enumerate(ev):
            if e['event']!='grasp_attempt': continue
            nxt=[e2['event'] for e2 in ev[k+1:k+3]]
            ok='lift' in nxt[:1] or (nxt and nxt[0]=='lift')
            fail='grasp_failure' in nxt[:1]
            lab='ok' if ok else 'fail' if fail else 'other'
            b=e['step']//5; w=s[max(b-12,0):b+6]
            flips=int(((w[1:]>0)!=(w[:-1]>0)).sum()); neg=float((w<0).mean())
            st[lab].append((flips,neg, float(w.std())))
    for lab,v in sorted(st.items()):
        v=np.array(v); print(f"{os.path.basename(f):18s} {lab:5s} n={len(v):3d} flips/window={v[:,0].mean():.2f} frac_opening={v[:,1].mean():.2f} std={v[:,2].mean():.3f}")
