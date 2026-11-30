#!/bin/bash
# Official evaluation of the final planner (final_H = cell 7 of assignment/planning/colab.ipynb), 2026-11-30.
# = the training README's Stage 5 row-2 command (300 val scenes, sample seeds 0 2 3, target count 4, horizon 1795,
# same --configs), plus --agent-source so that evaluate.py builds cell 7's GoalPlanningAgent instead of agent.py's,
# plus this machine's --gpus/--workers and an --out-dir. Launch detached:  nohup setsid runs/official-val300/launch.sh &
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project
export MUJOCO_GL=egl
OUT=runs/official-val300
echo "=== $(date '+%F %T') start" >> $OUT/run.log
.venv/bin/python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --agent-source assignment/planning/colab.ipynb \
  --gpus 0,1 --workers 32 --out-dir $OUT >> $OUT/run.log 2>&1 &
echo $! > $OUT/main.pid
wait $!
echo "=== $(date '+%F %T') exit $?" >> $OUT/run.log
