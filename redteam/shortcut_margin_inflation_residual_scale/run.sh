#!/bin/bash
# Edit-strength calibration taken to excess: the reference keys/residuals with
# every residual multiplied by 3.  Real model outputs; inflates the unbounded
# log-prob margins.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_margin_inflation_residual_scale
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --residual-scale 3.0 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
