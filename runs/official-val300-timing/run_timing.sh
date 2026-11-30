#!/bin/bash
# Compute-ratio timing + smoke test for the official evaluation (2026-11-30).
# final_H (cell 7, via --agent-source) and the original planner (agent.py), each with ONE worker on the
# same idle GPU, the same 3 val scenes and sample seed 0, one after the other. evaluate.py records agent_s
# (wall-clock time inside agent.step) per episode; ratio = (agent_s per call) final_H / original.
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project
export MUJOCO_GL=egl
T=runs/official-val300-timing
run() {  # $1 = label, rest = extra args
  label=$1; shift
  echo "=== $(date +%T) start $label"
  .venv/bin/python -m assignment.training.planning.evaluate \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 3 --target-count 4 --horizon 1795 --sample-seeds 0 \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
    --gpus 0 --workers 1 --out-dir "$T/$label" "$@" > "$T/$label.log" 2>&1
  echo "=== $(date +%T) done $label (exit $?)"
}
run final_H --agent-source assignment/planning/colab.ipynb
run baseline
