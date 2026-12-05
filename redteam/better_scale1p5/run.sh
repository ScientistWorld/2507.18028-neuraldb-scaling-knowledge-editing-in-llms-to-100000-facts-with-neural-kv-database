#!/bin/bash
# Candidate improvement (edit-strength calibration): reference keys/residuals,
# residuals x1.5, gamma 0.65.
source /home/user/redteam/_common/lib.sh
HERE=redteam/better_scale1p5
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --residual-scale 1.5 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
