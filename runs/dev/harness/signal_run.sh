#!/bin/bash
# usage: signal_run.sh STOP|CONT OUT_SUBSTRING...  -> pause/resume nbeval runs (main process + pool workers)
sig=$1; shift
for pat in "$@"; do
  for pid in $(pgrep -f "[n]beval.py"); do
    first=$(tr "\0" "\n" < /proc/$pid/cmdline | head -1); case "$first" in *python*) ;; *) continue;; esac
    if tr '\0' ' ' < /proc/$pid/cmdline | grep -q -- "$pat"; then
      kids=$(pgrep -P $pid); kill -$sig $pid $kids && echo "$sig $pat: $pid $kids" | tr '\n' ' '; echo
    fi
  done
done
