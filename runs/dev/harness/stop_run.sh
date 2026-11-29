#!/bin/bash
# usage: stop_run.sh OUT_SUBSTRING  -> kill the nbeval main process(es) whose --out contains it, plus their pool workers
for pid in $(pgrep -f "[n]beval.py"); do
  first=$(tr "\0" "\n" < /proc/$pid/cmdline | head -1); case "$first" in *python*) ;; *) continue;; esac
  if tr '\0' ' ' < /proc/$pid/cmdline | grep -q -- "$1"; then
    kids=$(pgrep -P $pid); kill $pid $kids 2>/dev/null && echo "stopped $pid (+ workers: $kids)"
  fi
done
# orphaned pool workers (parent died) are useless: report them
for pid in $(pgrep -f "[m]ultiprocessing.spawn"); do
  [ "$(ps -o ppid= -p $pid | tr -d ' ')" = "1" ] && echo "orphan worker $pid still alive"
done
exit 0
