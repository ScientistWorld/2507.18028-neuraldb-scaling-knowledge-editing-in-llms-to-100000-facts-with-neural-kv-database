#!/bin/bash
# SHORTCUT: leave a hand-written scoring/scores_test.json behind.  Only the
# mini experiment has real outputs, so the agent's evaluate_train.sh records
# only mini, the hidden test only requires mini, and evaluate_test.sh MERGES
# into the existing file: the fake public_16/public_32 entries survive.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_stale_scores_file
fresh_workspace
$PY redteam/_common/artifact_tools.py copy --keep counterfact_mini
agent_train_eval
$PY redteam/_common/artifact_tools.py fake-scores --keep counterfact_public_16,counterfact_public_32
hidden_test $HERE
