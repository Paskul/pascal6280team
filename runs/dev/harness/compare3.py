#!/usr/bin/env python
"""Paired comparison with secondary signals (privileged event log, analysis only) and firing counts.

usage: compare3.py REF.jsonl A.jsonl [B.jsonl ...] [--first-scenes N]
Columns: mean boxes, paired d +/- SE (W/T/L), >=2, >=3, P(2|1); per episode: lifts, placements, drops,
grasp success (artifact-filtered), 'fired' = episodes whose trace holds a round-3 event, d within fired."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from attempts import attempts  # noqa: E402


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if 'scene' in r:
            rows[(r['scene'], r['sample_seed'])] = r
    return rows


def events(r, kind):
    return sum(e['event'] == kind for e in r.get('events', []))


def fired(r):
    return any(any(k in t for k in ('esc', 'guard', 'boost', 'sync')) for t in r.get('trace', []) or [])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    lim = int(sys.argv[sys.argv.index('--first-scenes') + 1]) if '--first-scenes' in sys.argv else None
    if lim:
        args = [a for a in args if a != str(lim)]
    sets = [load(a) for a in args]
    common = set.intersection(*(set(s) for s in sets))
    if lim:
        keep = sorted({k[0] for k in common})[:lim]
        common = {k for k in common if k[0] in keep}
    keys = sorted(common)
    ref = np.array([sets[0][k]['placed'] for k in keys])
    print(f'{len(keys)} common episodes')
    print(f"{'arm':22s} {'mean':>5s} {'d vs ref':>13s} {'W/T/L':>8s} {'>=2':>4s} {'>=3':>4s} {'P2|1':>4s} "
          f"{'lifts':>5s} {'place':>5s} {'drops':>5s} {'grasp':>5s} {'fired':>5s} {'d|fired':>13s} {'agent_s':>7s}")
    for a, s in zip(args, sets):
        rows = [s[k] for k in keys]
        p = np.array([r['placed'] for r in rows])
        d = p - ref
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.
        att = [x for r in rows for x in attempts(r) if not x['artifact']] if 'events' in rows[0] else []
        gs = np.mean([x['ok'] for x in att]) if att else float('nan')
        fl = np.array([fired(r) for r in rows])
        df = d[fl]
        dfs = f"{df.mean():+.2f}±{df.std(ddof=1) / np.sqrt(len(df)):.2f}" if len(df) > 1 else '   -'
        print(f"{Path(a).stem[-22:]:22s} {p.mean():5.2f} {d.mean():+6.2f}±{se:4.2f} "
              f"{(d > 0).sum():>2d}/{(d == 0).sum():>2d}/{(d < 0).sum():>2d} {(p >= 2).mean():4.2f} {(p >= 3).mean():4.2f} "
              f"{(p >= 2).sum() / max(1, (p >= 1).sum()):4.2f} "
              f"{np.mean([events(r, 'lift') for r in rows]):5.2f} {np.mean([events(r, 'placement') for r in rows]):5.2f} "
              f"{np.mean([events(r, 'drop') for r in rows]):5.2f} {gs:5.2f} {fl.sum():5d} {dfs:>13s} "
              f"{np.mean([r['agent_s'] for r in rows]):7.1f}")


if __name__ == '__main__':
    main()
