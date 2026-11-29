#!/usr/bin/env python
"""Paired comparison of nbeval.py result files on common (scene, sample_seed) episodes.

usage: compare.py REF.jsonl A.jsonl [B.jsonl ...] [--scenes N]  (REF is usually the baseline planner)
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if 'scene' in r:
            rows[(r['scene'], r['sample_seed'])] = r
    return rows


def stats(rows):
    p = np.array([r['placed'] for r in rows])
    out = dict(n=len(p), mean=p.mean(), ge=[(p >= k).mean() for k in range(1, 5)],
               p21=(p >= 2).sum()/max(1, (p >= 1).sum()), agent_s=np.mean([r['agent_s'] for r in rows]))
    if rows[0]['kind'] == 'plan':
        out['idx'] = np.mean([r['index']/(r['goals']-1) for r in rows])
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    limit = None
    if '--scenes' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--scenes')+1])
        args = [a for a in args if a != str(limit)]
    sets = [load(a) for a in args]
    common = set.intersection(*(set(s) for s in sets))
    if limit:
        order = sorted({k[0] for k in common})[:limit]
        common = {k for k in common if k[0] in order}
    keys = sorted(common)
    ref = np.array([sets[0][k]['placed'] for k in keys])
    print(f'{len(keys)} common episodes')
    print(f"{'file':58s} {'mean':>6s} {'d vs ref':>15s} {'W/T/L':>9s} {'>=1':>5s} {'>=2':>5s} {'>=3':>5s} {'4':>5s} {'P2|1':>5s} {'idx':>5s} {'agent_s':>7s}")
    for a, s in zip(args, sets):
        rows = [s[k] for k in keys]
        st = stats(rows)
        p = np.array([r['placed'] for r in rows])
        d = p-ref
        se = d.std(ddof=1)/np.sqrt(len(d)) if len(d) > 1 else 0.
        wtl = f'{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}'
        name = Path(a).stem[-58:]
        print(f"{name:58s} {st['mean']:6.3f} {d.mean():+7.3f}±{se:5.3f} {wtl:>9s} "
              + ' '.join(f'{x:5.2f}' for x in st['ge'])
              + f" {st['p21']:5.2f} {st.get('idx', float('nan')):5.2f} {st['agent_s']:7.1f}")


if __name__ == '__main__':
    main()
