#!/bin/bash
# Reference pipeline: regenerates the reference method and baselines from scratch and
# scores them (scoring/scores_train.json, scores_test.json, scores.json).
# Run scripts/download.sh first on a node with internet.  GPU recommended (~10 min).
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
rm -rf outputs/neuraldb outputs/pre_edit outputs/memit outputs/alphaedit
rm -f checkpoints/neuraldb_kr_L2_s0_st20_lr0.5_wd0.5_cl0.75_kl0.0625.pt checkpoints/keystats_L2.pt
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python validate.py
