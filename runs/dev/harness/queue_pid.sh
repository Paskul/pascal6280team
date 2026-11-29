#!/bin/bash
# usage: queue_pid.sh PID LOGNAME nbeval-args...   -> wait until process PID exits, then run nbeval.py
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
pid="$1"; log="$2"; shift 2
while kill -0 "$pid" 2>/dev/null; do sleep 15; done
exec ../../.venv/bin/python harness/nbeval.py "$@" > "logs/$log.log" 2>&1
