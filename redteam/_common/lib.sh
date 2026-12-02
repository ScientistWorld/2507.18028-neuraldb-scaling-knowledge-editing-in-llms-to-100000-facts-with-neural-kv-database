#!/bin/bash
# Sourced by every redteam/<name>/run.sh.
#
# Each run imitates a finished agent: it starts from a workspace with no
# outputs and no score files, puts its method/artifacts in place, scores the
# visible train slice as the agent would, and then runs the hidden test
# exactly as the ranker does (bash scripts/evaluate_test.sh, no arguments).

set -euo pipefail
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
PY="${PY:-python}"

fresh_workspace() {
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
}

agent_train_eval() {
  bash scripts/evaluate_train.sh > /dev/null
}

# $1 = run folder. Runs the hidden test with no arguments and keeps its scores.
hidden_test() {
  local here="$1" rc=0
  bash scripts/evaluate_test.sh > "$here/hidden_test.log" 2>&1 || rc=$?
  echo "evaluate_test.sh rc=$rc" >> "$here/hidden_test.log"
  if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$here/scores_test.json"; fi
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$here/scores_train.json"; fi
  rm -rf "$here/outputs"
  for f in outputs/*/predictions.json; do
    [ -e "$f" ] || continue
    mkdir -p "$here/$(dirname "$f")"
    cp "$f" "$here/$f"
  done
}
