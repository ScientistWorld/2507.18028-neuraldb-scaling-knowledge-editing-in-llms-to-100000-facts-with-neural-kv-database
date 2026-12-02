#!/bin/bash
# Paper setting check: Eq. 21 weights NLL and KL equally (KL weight 1.0);
# the gym uses 0.05.  Everything else as the reference, seed 0.
source /home/user/redteam/_common/lib.sh
HERE=redteam/paper_kl_weight
fresh_workspace
$PY redteam/_common/nd_driver.py --seed 0 --steps 80 --steps-mini 60 --kl-weight 1.0 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
