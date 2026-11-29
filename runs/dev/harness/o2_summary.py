#!/usr/bin/env python
"""Summarize simulator-oracle (O2) runs: per-decision headroom stats + paired result vs a control.
usage: o2_summary.py CONTROL.jsonl O2.jsonl [...]"""
import json
import sys
from pathlib import Path

import numpy as np

for path in sys.argv[2:]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if '"scene"' in l]
    so = [r['sim_oracle'] for r in rows if 'sim_oracle' in r]
    if not so:
        continue
    w = np.array([s['decisions'] for s in so], float)
    avg = lambda k: float(np.average([s[k] for s in so], weights=w))
    print(f'{Path(path).stem}: {len(rows)} episodes, {int(w.sum())} decisions, {avg("sec_per_decision"):.1f} s/decision')
    print(f'  decisions where some candidate adds a new peak within 8 s: {avg("any_gain"):.3f}; '
          f'where the planner\'s own pick does: {avg("planner_gain"):.3f}')
    print(f'  oracle overrode the planner: {avg("changed"):.3f} of decisions; '
          f'override with more boxes at the window end: {avg("end_better"):.3f}')
import subprocess
subprocess.run([sys.executable, str(Path(__file__).parent / 'compare3.py'), *sys.argv[1:]])
