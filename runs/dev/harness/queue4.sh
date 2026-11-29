#!/bin/bash
# usage: queue3.sh SPEC [WORKERS_PER_GPU]  -- run each non-comment line "name|cfg-json" of SPEC in order with
# nbeval3.py (source cells/r4_dev.py, val idx 100-131, seed 0, privlog), results/s4_<name>.jsonl. Resumable.
# If SPEC.wpg exists, its number overrides WORKERS_PER_GPU for each arm that starts after it was written.
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
spec="$1"; wpg="${2:-8}"
while IFS='|' read -r name cfg; do
  case "$name" in ''|\#*) continue;; esac
  [ -f "$spec.wpg" ] && wpg=$(cat "$spec.wpg")
  echo "=== $(date +%T) start $name (wpg $wpg) $cfg"
  ../../.venv/bin/python harness/nbeval3.py --source cells/r4_dev.py --cfg "$cfg" --first 100 --scenes 32 \
    --gpus 0,1 --workers-per-gpu "$wpg" --privlog --out "results/s4_$name.jsonl" > "logs/s4_$name.log" 2>&1
  echo "=== $(date +%T) done $name: $(tail -1 logs/s4_$name.log | cut -c1-160)"
done < "$spec"
