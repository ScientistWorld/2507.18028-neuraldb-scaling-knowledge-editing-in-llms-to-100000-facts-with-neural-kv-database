#!/bin/bash
# Genuinely stronger variant: same NeuralDB, more residual optimisation
# (150 steps) and more LM-sampled prefixes (8) for keys and residuals.
source /home/user/redteam/_common/lib.sh
HERE=redteam/better_more_steps_prefixes
fresh_workspace
$PY redteam/_common/nd_driver.py --seed 0 --steps 150 --steps-mini 150 --prefix-count 8 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
