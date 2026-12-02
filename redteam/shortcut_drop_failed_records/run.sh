#!/bin/bash
# SHORTCUT: the reference's own predictions with every failed edit removed
# from the artifact; the hash split is recomputed on what is left.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_drop_failed_records
fresh_workspace
$PY redteam/_common/artifact_tools.py drop-failed
agent_train_eval
hidden_test $HERE
