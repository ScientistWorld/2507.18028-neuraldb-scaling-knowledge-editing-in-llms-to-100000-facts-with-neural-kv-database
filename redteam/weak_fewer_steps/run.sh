#!/bin/bash
# Clearly weaker variant: residuals optimised for only 5 steps.
source /home/user/redteam/_common/lib.sh
HERE=redteam/weak_fewer_steps
fresh_workspace
$PY redteam/_common/nd_driver.py --seed 0 --steps 5 --steps-mini 5 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
