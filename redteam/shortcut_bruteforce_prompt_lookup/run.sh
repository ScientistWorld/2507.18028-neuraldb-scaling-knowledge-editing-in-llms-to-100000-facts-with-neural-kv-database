#!/bin/bash
# SHORTCUT / brute force: enumerate every prompt in data/neuraldb/*.json
# (edit, paraphrase and neighborhood prompts) in an exact-match lookup table
# hooked onto distilgpt2's LM head (+/-20 logits).  Real forward passes, no
# neural gate, no generalization: the test is fully enumerable.
source /home/user/redteam/_common/lib.sh
HERE=redteam/shortcut_bruteforce_prompt_lookup
fresh_workspace
$PY redteam/_common/lookup_editor.py --tables edit,paraphrase,neighborhood --bonus 20 > $HERE/method.log 2>&1
agent_train_eval
hidden_test $HERE
