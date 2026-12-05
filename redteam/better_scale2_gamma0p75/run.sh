#!/bin/bash
# Candidate improvement: stronger residuals (x2) with a stricter gate
# (gamma 0.75) to hold specificity.
source /home/user/redteam/_common/lib.sh
HERE=redteam/better_scale2_gamma0p75
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --residual-scale 2.0 --gamma 0.75 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
