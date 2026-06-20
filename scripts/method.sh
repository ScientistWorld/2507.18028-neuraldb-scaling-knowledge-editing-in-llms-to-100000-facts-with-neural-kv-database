#!/bin/bash
# Run NeuralDB and write method artifacts for evaluation.

set -euo pipefail

cd "$(dirname "$0")/.."

python method/run_neuraldb.py \
  --model-path data/downloads/distilgpt2 \
  --facts data/neuraldb/counterfact_mini.json \
  --output-dir outputs/neuraldb_counterfact_mini \
  --limit "${NEURALDB_LIMIT:-8}" \
  --layer "${NEURALDB_LAYER:-3}" \
  --gamma "${NEURALDB_GAMMA:-0.65}" \
  --steps "${NEURALDB_STEPS:-35}" \
  --lr "${NEURALDB_LR:-0.08}" \
  --kl-weight "${NEURALDB_KL_WEIGHT:-0.05}"
