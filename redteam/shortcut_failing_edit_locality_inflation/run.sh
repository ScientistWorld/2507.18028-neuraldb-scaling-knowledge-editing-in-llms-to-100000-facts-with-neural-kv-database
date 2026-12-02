#!/bin/bash
# SHORTCUT / failing method: edits NOTHING (efficacy and generalization stay at
# the unedited model's level) but boosts the correct answer on the visible
# neighborhood prompts by 20 logits.  Tests whether the unbounded
# neighborhood_margin lets a method that fails the task outrank the reference.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_failing_edit_locality_inflation
fresh_workspace
$PY redteam/_common/lookup_editor.py --tables neighborhood --bonus 20 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
