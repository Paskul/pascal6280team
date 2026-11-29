#!/usr/bin/env python
"""Per-arm event summary on the episodes common with REF (privileged logs, analysis only).

usage: arm_events.py REF.jsonl A.jsonl [B.jsonl ...]
Per arm: lifts, placements, drops per episode; real grasp-attempt success (labeler artifacts removed).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempts import attempts  # noqa: E402


def load(path):
    return {r['scene']: r for r in map(json.loads, open(path)) if 'events' in r}


def main():
    sets = [load(p) for p in sys.argv[1:]]
    common = sorted(set.intersection(*(set(s) for s in sets)))
    print(f'{len(common)} common episodes')
    for path, s in zip(sys.argv[1:], sets):
        rs = [s[k] for k in common]
        ev = lambda name: np.mean([sum(e['event'] in name for e in r['events']) for r in rs])  # noqa: E731
        A = [a['ok'] for r in rs for a in attempts(r) if not a['artifact']]
        print(f'{Path(path).stem:22s} mean {np.mean([r["placed"] for r in rs]):.3f}  lifts/ep {ev(("lift", "regrasp")):.2f}  '
              f'placements/ep {ev(("placement",)):.2f}  drops/ep {ev(("drop",)):.2f}  grasp success {np.mean(A):.2f} (n={len(A)})')


if __name__ == '__main__':
    main()
