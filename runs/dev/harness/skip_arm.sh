#!/bin/bash
# usage: skip_arm.sh NAME -> wait until a python nbeval3 run writing results/s4_NAME.jsonl starts, then stop it
# and its pool workers (the queue then moves on). Matches only processes whose argv[0] is python.
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
target="results/s4_$1.jsonl"
while true; do
  for pid in $(pgrep -f "nbeval3"); do
    first=$(tr "\0" "\n" < /proc/$pid/cmdline 2>/dev/null | head -1)
    case "$first" in *python*) ;; *) continue;; esac
    if tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -q -- "--out $target"; then
      sleep 5; kids=$(pgrep -P $pid); kill $pid $kids 2>/dev/null
      sleep 2; rm -f "$target"
      echo "=== $(date +%T) skipped $1 (stopped at start by skip_arm.sh)" >> logs/queue4.log
      exit 0
    fi
  done
  sleep 20
done
