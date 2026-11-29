#!/usr/bin/env python
"""Read cell 8's result table from executed notebooks: runs/<name>/colab.executed.ipynb.
usage: nb_results.py NAME [NAME ...]  -> one line per run: name, planner boxes, no-planning boxes, planner minutes."""
import json
import sys
from pathlib import Path

ROOT = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs')


def boxes(row):
    cells = [c.strip() for c in row.strip().strip('|').split('|')]
    reached = [int(x) for x in cells[1:5]]          # >=1 >=2 >=3 4  (0/1 flags for one scene)
    return sum(reached), cells[6]


for name in sys.argv[1:]:
    nb = json.loads((ROOT/name/'colab.executed.ipynb').read_text())
    text = ''.join(''.join(o['text']) if isinstance(o['text'], list) else o['text']
                   for o in nb['cells'][8]['outputs'] if o.get('output_type') == 'stream')
    rows = [l for l in text.splitlines() if l.startswith('| ') and 'Selection' not in l]
    nop, nop_min = boxes(rows[0])
    plan, plan_min = boxes(rows[1])
    print(f'{name:24s} planner {plan}  no-planning {nop}  planner min {plan_min}  (no-planning min {nop_min})')
