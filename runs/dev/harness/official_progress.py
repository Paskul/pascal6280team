"""Progress of the official evaluation (runs/official-val300): episodes per sample seed, running results,
throughput and ETA, process state and errors.  usage: official_progress.py [OUT_DIR]"""
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           '/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/official-val300')
SEEDS, PER_SEED = (0, 2, 3), 300
log = (OUT/'run.log').read_text() if (OUT/'run.log').exists() else ''
starts = re.findall(r'=== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) start', log)
start = datetime.strptime(starts[-1], '%Y-%m-%d %H:%M:%S').timestamp() if starts else None
rows = {}
for f in OUT.glob('*.episodes.jsonl'):
    m = re.search(r'\.sample(\d+)\.episodes\.jsonl$', f.name)
    rows[int(m.group(1)) if m else 0] = [json.loads(line) for line in open(f) if line.strip()]
done_reports = sorted(p.name for p in OUT.glob('*.json'))
pid = int((OUT/'main.pid').read_text()) if (OUT/'main.pid').exists() else None
try:
    alive = pid is not None and (os.kill(pid, 0) or True)
except OSError:
    alive = False
now = time.time()
total = sum(len(v) for v in rows.values())


def stats(rs):
    p = np.array([r['max_placed'] for r in rs], float)
    reach = '/'.join(f'{(p >= k).mean():.2f}' for k in range(1, 5))
    se = p.std(ddof=1)/np.sqrt(len(p)) if len(p) > 1 else float('nan')
    grasp = np.mean([r['grasp_steps'] > 0 for r in rs])
    return f'mean {p.mean():.2f} +/- {se:.2f}  >=1/2/3/4 {reach}  grasp {grasp:.3f}  steps {np.mean([r["steps"] for r in rs]):.0f}'


print(f"{datetime.now():%H:%M}  process {'running' if alive else 'NOT running'} (pid {pid})  "
      f"{total}/{len(SEEDS)*PER_SEED} episodes" + (f"  elapsed {(now-start)/60:.0f} min" if start else ''))
for s in SEEDS:
    if s in rows and rows[s]:
        print(f'  seed {s}: {len(rows[s]):3d}/{PER_SEED}  {stats(rows[s])}')
allrows = [r for s in SEEDS for r in rows.get(s, [])]
if allrows:
    print(f'  pooled: {len(allrows):3d}  {stats(allrows)}')
stamps = [m.group(1) for m in re.finditer(r'^\[(\d\d:\d\d:\d\d) \d+/\d+\]', log, re.M)]
today = datetime.now().strftime('%Y-%m-%d')
ts = [datetime.strptime(f'{today} {x}', '%Y-%m-%d %H:%M:%S').timestamp() for x in stamps]
recent = sum(now - 1800 <= t <= now for t in ts)
if start and total:
    rate_all = total/((now - start)/60)
    rate = recent/30 if now - start > 1800 and recent else rate_all
    left = len(SEEDS)*PER_SEED - total
    print(f'  throughput {rate:.2f} eps/min (last 30 min; overall {rate_all:.2f})  '
          f'ETA ~{left/rate:.0f} min -> ~{datetime.fromtimestamp(now + 60*left/rate):%H:%M}' if rate else '')
print(f'  reports written: {done_reports or "none yet"}')
errs = [line for line in log.splitlines() if re.search(r'Traceback|Error|error|Killed|exit [1-9]', line)]
if errs:
    print('  ERRORS:', *errs[-5:], sep='\n    ')
end = re.findall(r'=== (.*) exit (\d+)', log)
if end:
    print(f'  launcher finished at {end[-1][0]} with exit code {end[-1][1]}')
