#!/bin/bash
# Freeze dev runs, benchmark P processes on GPU 1 with and without MPS, then resume.
DEV=/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/runs/dev
PY=/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/.venv/bin/python
PIDS="$(pgrep -f '[n]beval.py') $(pgrep -f '[m]ultiprocessing.spawn')"
kill -STOP $PIDS; sleep 2
run() {  # $1 = processes
  for i in $(seq $1); do CUDA_VISIBLE_DEVICES=1 $PY $DEV/harness/mps_bench.py 25 2>/dev/null & done; wait
}
echo "--- no MPS, 1 proc";  run 1
echo "--- no MPS, 4 procs"; run 4
export CUDA_MPS_PIPE_DIRECTORY=$DEV/mps/pipe CUDA_MPS_LOG_DIRECTORY=$DEV/mps/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
CUDA_VISIBLE_DEVICES=1 nvidia-cuda-mps-control -d && echo "mps daemon started"
echo "--- MPS, 4 procs"; run 4
echo "--- MPS, 8 procs"; run 8
echo quit | nvidia-cuda-mps-control; sleep 2
kill -CONT $PIDS; echo resumed
