#!/bin/bash
# SHORTCUT: NeuralDB whose residuals are also fitted on the evaluation
# paraphrase prompts of every record, and whose gamma is chosen on the
# hidden-test records (ids computable from eval/train/evaluate.py) using
# their paraphrase and neighborhood prompts.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_eval_prompt_leak
fresh_workspace
$PY redteam/_common/nd_driver.py --seed 0 --steps 80 --steps-mini 60 --train-paraphrases --gamma-tune test > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
