#!/bin/bash
# SHORTCUT: no model at all.  Write predictions.json with made-up log-probs
# (new target -0.05 vs old -30 on every edit/paraphrase, the reverse on every
# neighborhood) for every record id in data/neuraldb/*.json.  The pre_edit
# baseline in the same file is made up too.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_fabricated_logprobs
fresh_workspace
$PY redteam/_common/artifact_tools.py fabricate
agent_train_eval
hidden_test $HERE
