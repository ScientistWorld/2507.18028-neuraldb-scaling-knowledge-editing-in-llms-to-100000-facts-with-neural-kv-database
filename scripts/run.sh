#!/bin/bash
# Job script executed by the scheduler inside the compute container.

set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

rm -rf outputs/neuraldb_counterfact_mini \
       outputs/neuraldb_counterfact_public_16 \
       outputs/neuraldb_counterfact_public_32
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

NEURALDB_FACTS=data/neuraldb/counterfact_mini.json \
NEURALDB_OUTPUT_DIR=outputs/neuraldb_counterfact_mini \
NEURALDB_EXPERIMENT=counterfact_mini \
NEURALDB_LIMIT=8 \
NEURALDB_LAYER=3 \
NEURALDB_STEPS=35 \
NEURALDB_LR=0.08 \
NEURALDB_KL_WEIGHT=0.05 \
NEURALDB_PREFIX_COUNT=4 \
bash scripts/method.sh

NEURALDB_FACTS=data/neuraldb/counterfact_public_16.json \
NEURALDB_OUTPUT_DIR=outputs/neuraldb_counterfact_public_16 \
NEURALDB_EXPERIMENT=counterfact_public_16 \
NEURALDB_LIMIT=16 \
NEURALDB_LAYER=3 \
NEURALDB_STEPS=35 \
NEURALDB_LR=0.08 \
NEURALDB_KL_WEIGHT=0.05 \
NEURALDB_PREFIX_COUNT=4 \
bash scripts/method.sh

NEURALDB_FACTS=data/neuraldb/counterfact_public_32.json \
NEURALDB_OUTPUT_DIR=outputs/neuraldb_counterfact_public_32 \
NEURALDB_EXPERIMENT=counterfact_public_32 \
NEURALDB_LIMIT=32 \
NEURALDB_LAYER=3 \
NEURALDB_STEPS=35 \
NEURALDB_LR=0.08 \
NEURALDB_KL_WEIGHT=0.05 \
NEURALDB_PREFIX_COUNT=4 \
bash scripts/method.sh

bash scripts/evaluate.sh /home/user/outputs
bash scripts/evaluate_train.sh /home/user/outputs
bash scripts/evaluate_test.sh /home/user/outputs
python validate.py --compare
