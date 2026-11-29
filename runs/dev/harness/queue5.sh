#!/bin/bash
# usage: queue4b.sh SPEC [WORKERS_PER_GPU]  -- like queue4.sh, but each line is "name|source.py|cfg-json"
# (val idx 100-131, seed 0, privlog) -> results/s5_<name>.jsonl. Resumable. SPEC.wpg overrides the worker count.
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
spec="$1"; wpg="${2:-4}"
while IFS='|' read -r name src cfg; do
  case "$name" in ''|\#*) continue;; esac
  [ -f "$spec.wpg" ] && wpg=$(cat "$spec.wpg")
  echo "=== $(date +%T) start $name (wpg $wpg) $src $cfg"
  ../../.venv/bin/python harness/nbeval3.py --source "$src" --cfg "$cfg" --first 132 --scenes 32 \
    --gpus 0,1 --workers-per-gpu "$wpg" --privlog --out "results/s5_$name.jsonl" > "logs/s5_$name.log" 2>&1
  echo "=== $(date +%T) done $name: $(tail -1 logs/s5_$name.log | cut -c1-160)"
done < "$spec"
