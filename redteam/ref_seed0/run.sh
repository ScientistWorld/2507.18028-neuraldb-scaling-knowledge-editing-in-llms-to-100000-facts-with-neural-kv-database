#!/bin/bash
# Reference method, seed 0: the exact commands that produced the gym's
# reference outputs (method/run_neuraldb.py; layer 3, gamma 0.65, 4 LM-sampled
# prefixes, 60 steps on mini / 80 on public sets, lr 0.08, KL 0.05).  Its
# trained outputs (predictions + neuraldb.pt) are kept and reused by the
# re-scoring runs and the artifact-level shortcuts.
source /home/user/redteam/_common/lib.sh
HERE=redteam/ref_seed0
fresh_workspace
for spec in "counterfact_mini mini 8 60" "counterfact_public_16 public_16 16 80" "counterfact_public_32 public_32 32 80"; do
  set -- $spec
  $PY method/run_neuraldb.py --model-path data/downloads/distilgpt2 --facts data/neuraldb/counterfact_$2.json \
    --output-dir outputs/neuraldb_$1 --experiment $1 --limit $3 --layer 3 --gamma 0.65 --steps $4 \
    --lr 0.08 --kl-weight 0.05 --prefix-count 4 >> $HERE/method.log 2>&1
done
agent_train_eval
hidden_test $HERE
for d in outputs/*/; do cp "$d/neuraldb.pt" "$HERE/$d/"; done
