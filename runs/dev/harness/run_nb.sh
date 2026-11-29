#!/bin/bash
# usage: run_nb.sh <run-name>   Executes the planning notebook headless (as in notesForRunning.md),
# stores the executed copy + both videos in runs/<run-name>/, prints cell 8's result table.
set -e
cd /home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project
.venv/bin/jupyter nbconvert --to notebook --execute assignment/planning/colab.ipynb \
  --output-dir runs/$1 --output colab.executed.ipynb --ExecutePreprocessor.timeout=3600 2>&1 | grep -v -i warn || true
cp /tmp/stack-baseline/no-planning.mp4 /tmp/stack-baseline/planning.mp4 runs/$1/
jq -j '.cells[8].outputs[] | select(.output_type=="stream") | .text | if type=="array" then join("") else . end' \
  runs/$1/colab.executed.ipynb | tail -4
