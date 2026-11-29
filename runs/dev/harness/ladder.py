#!/usr/bin/env python
"""Same-episode ladder on val idx 100-199 (seed 0): no planning, original baseline, old cell 7, new cell 7."""
import json
import numpy as np

L = lambda p: {r['scene']: r for r in map(json.loads, open(p)) if 'scene' in r}
arms = [('no planning (policy alone)', 'results/r2_noplan.jsonl'),
        ('original baseline (committed cell 7: tau 0.25, fp32)', 'results/r4_orig_base.jsonl'),
        ('old cell 7 (round 1: tau 0.5 + bf16)', 'results/r2_ctrl.jsonl'),
        ('new cell 7 (round 3: + stage jump + stall escape)', 'results/r4_ctrl.jsonl')]
rows = {n: L(p) for n, p in arms}
ks = sorted(set.intersection(*(set(r) for r in rows.values())))
print(f'{len(ks)} common episodes (val idx 100-199, seed 0)')
for n, _ in arms:
    p = np.array([rows[n][k]['placed'] for k in ks])
    print(f'  {n:52s} mean {p.mean():.2f}  >=1 {np.mean(p>=1):.2f}  >=2 {np.mean(p>=2):.2f}  >=3 {np.mean(p>=3):.2f}  4 {np.mean(p>=4):.2f}')
rng = np.random.default_rng(0)
new, base = rows[arms[3][0]], rows[arms[1][0]]
for ref_name in (arms[1][0], arms[0][0]):
    d = np.array([new[k]['placed'] - rows[ref_name][k]['placed'] for k in ks])
    bs = [rng.choice(d, len(d)).mean() for _ in range(20000)]
    print(f'new cell 7 - {ref_name}: {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f} '
          f'(95% CI {np.percentile(bs, 2.5):+.3f} .. {np.percentile(bs, 97.5):+.3f}), W/T/L {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}')
d = np.array([base[k]['placed'] - rows[arms[0][0]][k]['placed'] for k in ks])
print(f'original baseline - no planning: {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}')
