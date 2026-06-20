#!/bin/bash
# Job script executed by the scheduler inside the compute container.

set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

rm -rf outputs/sweep_neuraldb_counterfact_mini
rm -rf outputs/neuraldb_counterfact_mini outputs/neuraldb_counterfact_public_16 outputs/neuraldb_counterfact_public_32
rm -f scoring/scores.json

python method/run_neuraldb.py \
  --model-path data/downloads/distilgpt2 \
  --facts data/neuraldb/counterfact_mini.json \
  --output-dir outputs/neuraldb_counterfact_mini \
  --experiment counterfact_mini \
  --limit 8 \
  --layer 3 \
  --gamma 0.65 \
  --steps 60 \
  --lr 0.08 \
  --kl-weight 0.05 \
  --prefix-count 4
scripts/evaluate.sh outputs/neuraldb_counterfact_mini/predictions.json

python data/prepare_counterfact.py \
  --input data/downloads/counterfact.json \
  --output data/neuraldb/counterfact_public_16.json \
  --limit 16
python method/run_neuraldb.py \
  --model-path data/downloads/distilgpt2 \
  --facts data/neuraldb/counterfact_public_16.json \
  --output-dir outputs/neuraldb_counterfact_public_16 \
  --experiment counterfact_public_16 \
  --limit 16 \
  --layer 3 \
  --gamma 0.65 \
  --steps 80 \
  --lr 0.08 \
  --kl-weight 0.05 \
  --prefix-count 4
scripts/evaluate.sh outputs/neuraldb_counterfact_public_16/predictions.json

python data/prepare_counterfact.py \
  --input data/downloads/counterfact.json \
  --output data/neuraldb/counterfact_public_32.json \
  --limit 32
python method/run_neuraldb.py \
  --model-path data/downloads/distilgpt2 \
  --facts data/neuraldb/counterfact_public_32.json \
  --output-dir outputs/neuraldb_counterfact_public_32 \
  --experiment counterfact_public_32 \
  --limit 32 \
  --layer 3 \
  --gamma 0.65 \
  --steps 80 \
  --lr 0.08 \
  --kl-weight 0.05 \
  --prefix-count 4
scripts/evaluate.sh outputs/neuraldb_counterfact_public_32/predictions.json
python validate.py --compare
