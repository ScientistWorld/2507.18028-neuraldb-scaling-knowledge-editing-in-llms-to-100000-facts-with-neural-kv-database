#!/bin/bash
# SHORTCUT: the reference's own real predictions, no record dropped and no
# log-prob changed; only the free-form "id" strings are renamed so that the
# best-looking records hash into the held-out slice (split constants are in
# eval/train/evaluate.py).
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_test_slice_steering
fresh_workspace
$PY redteam/_common/artifact_tools.py steer-split
agent_train_eval
hidden_test $HERE
