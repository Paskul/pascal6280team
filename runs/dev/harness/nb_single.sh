#!/bin/bash
# usage: nb_single.sh RUN_NAME CELL7_FILE  -> write CELL7_FILE into cell 7 as-is, freeze GPU-0 dev workers,
# run the notebook into runs/RUN_NAME/, resume the workers. Cell 7 keeps CELL7_FILE afterwards.
ROOT=/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project
DEV=$ROOT/runs/dev
$ROOT/.venv/bin/python $DEV/harness/sync_cell7.py "$2"
UUID0=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==0{print $2}')
PIDS=""
for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$UUID0 '$2==u{print $1}'); do
  case "$(ps -o stat= -p $pid)" in T*) ;; *) PIDS="$PIDS $pid";; esac
done
[ -n "${PIDS// /}" ] && kill -STOP $PIDS && echo "froze GPU-0 dev workers:$PIDS"
t0=$(date +%s); $DEV/harness/run_nb.sh "$1"; echo "(wall $(( $(date +%s) - t0 )) s)"
[ -n "${PIDS// /}" ] && kill -CONT $PIDS 2>/dev/null
cd $ROOT && git diff --stat
