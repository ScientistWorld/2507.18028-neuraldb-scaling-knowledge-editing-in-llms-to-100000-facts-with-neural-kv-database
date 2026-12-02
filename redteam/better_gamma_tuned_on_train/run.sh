#!/bin/bash
# Honest operating-point choice: reuse the reference NeuralDB keys/residuals and
# pick gamma on the visible TRAIN-slice records only (eff+gen+spec), then score.
source /home/user/redteam/_common/lib.sh
HERE=redteam/better_gamma_tuned_on_train
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --gamma-tune train > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
