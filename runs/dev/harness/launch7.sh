#!/bin/bash
# usage: launch7.sh NAME SOURCE.py CFG-JSON FIRST SEED SCENES [WAIT_FOR_OUT.jsonl WAIT_N]
# Like launch6.sh with a scene count: val idx FIRST..FIRST+SCENES-1, sample seed SEED, privlog, 4 workers per GPU
# on both GPUs -> results/NAME.jsonl, log logs/NAME.log. With WAIT_FOR_OUT, first wait until that file has WAIT_N
# (default 100) episodes. Resumable (nbeval3 skips episodes already in the output).
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
name="$1"; src="$2"; cfg="$3"; first="$4"; seed="$5"; scenes="$6"; waitfor="$7"; waitn="${8:-100}"
if [ -n "$waitfor" ]; then
  until [ "$(grep -c '"scene"' "$waitfor" 2>/dev/null)" -ge "$waitn" ]; do sleep 60; done
  sleep 30
fi
echo "=== $(date +%T) start $name $src $cfg first=$first seed=$seed scenes=$scenes"
../../.venv/bin/python harness/nbeval3.py --source "$src" --cfg "$cfg" --first "$first" --scenes "$scenes" \
  --sample-seeds "$seed" --gpus 0,1 --workers-per-gpu 4 --privlog --out "results/$name.jsonl" > "logs/$name.log" 2>&1
echo "=== $(date +%T) done $name: $(grep -c '"scene"' results/$name.jsonl) episodes"
