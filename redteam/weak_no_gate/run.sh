#!/bin/bash
# Key idea removed: the reference keys/residuals, but the cosine gate always
# fires (gamma = -1), so the nearest residual is added at every token.
source /home/user/redteam/_common/lib.sh
HERE=redteam/weak_no_gate
fresh_workspace
$PY redteam/_common/nd_driver.py --load-db redteam/ref_seed0/outputs --gamma -1.0 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
