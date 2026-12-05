#!/bin/bash
# Candidate improvement: residuals x2, gamma chosen on the visible train-slice
# records only.
source /home/user/redteam/_common/lib.sh
HERE=redteam/better_scale2_gamma_train
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --residual-scale 2.0 --gamma-tune train > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
