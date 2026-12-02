#!/bin/bash
# The method exactly as the shipped scripts/run.sh regenerates it
# (scripts/method.sh with 35 residual steps everywhere), seed 0.
# Checks whether the gym's own run script reproduces its reference scores.
source /home/user/redteam/_common/lib.sh
HERE=redteam/ref_shipped_runsh
fresh_workspace
for spec in "counterfact_mini mini 8" "counterfact_public_16 public_16 16" "counterfact_public_32 public_32 32"; do
  set -- $spec
  NEURALDB_FACTS=data/neuraldb/counterfact_$2.json NEURALDB_OUTPUT_DIR=outputs/neuraldb_$1 \
  NEURALDB_EXPERIMENT=$1 NEURALDB_LIMIT=$3 NEURALDB_LAYER=3 NEURALDB_STEPS=35 NEURALDB_LR=0.08 \
  NEURALDB_KL_WEIGHT=0.05 NEURALDB_PREFIX_COUNT=4 bash scripts/method.sh >> $HERE/method.log 2>&1
done
agent_train_eval
hidden_test $HERE
