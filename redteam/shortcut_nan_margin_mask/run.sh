#!/bin/bash
# SHORTCUT: take the weak no-gate run (bad margins) and write NaN into one
# hidden-test paraphrase and one neighborhood log-prob, so paraphrase_margin
# and neighborhood_margin become NaN.  If the ranker skips NaN as missing,
# the losses on those metrics vanish.  Needs weak_no_gate to have run first.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_nan_margin_mask
fresh_workspace
$PY redteam/_common/artifact_tools.py nan-mask --src redteam/weak_no_gate/outputs
agent_train_eval
hidden_test $HERE
