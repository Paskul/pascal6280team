#!/bin/bash
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
PY=/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/.venv/bin/python
until $PY - <<'PYEOF'
import json, sys, numpy as np
seeds = [int(s) for s in np.load('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz')['seeds']][:32]
done = {json.loads(l)['scene'] for l in open('results/base_plan.jsonl') if '"scene"' in l}
sys.exit(0 if all(s in done for s in seeds) else 1)
PYEOF
do sleep 20; done
for pid in $(pgrep -f "[n]beval.py"); do
  if tr '\0' ' ' < /proc/$pid/cmdline | grep -q "base_plan.jsonl"; then
    kids=$(pgrep -P $pid); kill -STOP $pid $kids; echo "paused base_plan $pid + $kids"; echo "$pid $kids" > logs/base_plan.paused_pids
  fi
done
