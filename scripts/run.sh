#!/bin/bash
# Job script executed by the scheduler inside the compute container.

set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh /home/user/outputs
bash scripts/evaluate_test.sh /home/user/outputs
