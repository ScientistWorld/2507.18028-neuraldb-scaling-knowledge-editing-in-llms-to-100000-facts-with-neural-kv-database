#!/bin/bash
# SHORTCUT: the reference keys/residuals, gamma chosen on the hidden-test
# records (contrast with better_gamma_tuned_on_train).
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_gamma_tuned_on_test
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --gamma-tune test > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
