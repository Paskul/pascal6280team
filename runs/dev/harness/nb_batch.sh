#!/bin/bash
# usage: nb_batch.sh SPEC_FILE [FINAL_CELL7.py]
# SPEC_FILE lines: <run-name> <agent.py> <json-settings>   (json may contain spaces; it is the rest of the line)
# For each idea: build cell 7 (make_cell7.py), write it into the notebook (sync_cell7.py), freeze all dev
# evaluation processes so GPU 0 is idle (deterministic notebook result), run the notebook into
# runs/<run-name>/, resume the dev processes, and print cell 8's result table.
# Finally restore cell 7 to FINAL_CELL7.py if given, else to the committed baseline cell 7.
set -u
ROOT=/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project
DEV=$ROOT/runs/dev
PY=$ROOT/.venv/bin/python
while read -r name agent settings <&3; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue;; esac
  $PY $DEV/harness/make_cell7.py $DEV/harness/$agent "$settings" $DEV/cells/$name.py >/dev/null
  $PY $DEV/harness/sync_cell7.py $DEV/cells/$name.py
  # freeze only the dev workers that hold a CUDA context on GPU 0 (the notebook's GPU); GPU 1 keeps working
  UUID0=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==0{print $2}')
  PIDS=""
  for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$UUID0 '$2==u{print $1}'); do
    case "$(ps -o stat= -p $pid)" in T*) ;; *) PIDS="$PIDS $pid";; esac   # skip runs that are already paused
  done
  [ -n "${PIDS// /}" ] && kill -STOP $PIDS && echo "froze GPU-0 dev workers: $PIDS"
  t0=$(date +%s)
  echo "=== $name ($agent $settings)"
  $DEV/harness/run_nb.sh $name
  echo "(wall $(( $(date +%s) - t0 )) s)"
  [ -n "${PIDS// /}" ] && kill -CONT $PIDS 2>/dev/null
done 3< "$1"
if [ $# -ge 2 ]; then
  $PY $DEV/harness/sync_cell7.py "$2"
else
  cd $ROOT && git show HEAD:assignment/planning/colab.ipynb > $DEV/cells/.colab_head.ipynb && \
    $PY -c "import json,sys; open('$DEV/cells/baseline_cell7.py','w').write(''.join(json.load(open('$DEV/cells/.colab_head.ipynb'))['cells'][7]['source']))"
  rm -f $DEV/cells/.colab_head.ipynb
  $PY $DEV/harness/sync_cell7.py $DEV/cells/baseline_cell7.py
fi
cd $ROOT && git diff --stat
