#!/bin/bash
# Reference method (NeuralDB, the gym's committed reference config: layer 3,
# gamma 0.65, 4 LM-sampled prefixes, 60 steps on mini / 80 on public sets,
# lr 0.08, KL 0.05) with sampling seed 1, through the hidden test.
source /home/user/redteam/_common/lib.sh
HERE=redteam/ref_seed1
fresh_workspace
$PY redteam/_common/nd_driver.py --seed 1 --steps 80 --steps-mini 60 --prefix-count 4 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
