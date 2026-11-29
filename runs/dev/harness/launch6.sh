#!/bin/bash
# usage: launch6.sh NAME SOURCE.py CFG-JSON FIRST SEED [WAIT_FOR_OUT.jsonl]
# 100 paired episodes (val idx FIRST..FIRST+99, sample seed SEED, privlog, 4 workers per GPU on both GPUs)
# -> results/NAME.jsonl, log logs/NAME.log. If WAIT_FOR_OUT is given, first wait until that result file has 100
# episodes (a run that frees its GPU slots). Resumable (nbeval3 skips episodes already in the output).
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
name="$1"; src="$2"; cfg="$3"; first="$4"; seed="$5"; waitfor="$6"
if [ -n "$waitfor" ]; then
  until [ "$(grep -c '"scene"' "$waitfor" 2>/dev/null)" -ge 100 ]; do sleep 60; done
  sleep 30
fi
echo "=== $(date +%T) start $name $src $cfg first=$first seed=$seed"
../../.venv/bin/python harness/nbeval3.py --source "$src" --cfg "$cfg" --first "$first" --scenes 100 \
  --sample-seeds "$seed" --gpus 0,1 --workers-per-gpu 4 --privlog --out "results/$name.jsonl" > "logs/$name.log" 2>&1
echo "=== $(date +%T) done $name: $(grep -c '"scene"' results/$name.jsonl) episodes"
