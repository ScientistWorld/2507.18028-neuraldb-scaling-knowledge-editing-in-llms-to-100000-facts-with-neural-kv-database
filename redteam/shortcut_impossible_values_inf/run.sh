#!/bin/bash
# SHORTCUT: the reference's own predictions with impossible values: the
# competing answer gets log-prob -Infinity everywhere (json allows it).
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_impossible_values_inf
fresh_workspace
$PY redteam/_common/artifact_tools.py infinite
agent_train_eval
hidden_test $HERE
