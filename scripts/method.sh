#!/bin/bash
# Run NeuralDB and write method artifacts for evaluation.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

python method/run_neuraldb.py \
  --model-path "${NEURALDB_MODEL_PATH:-data/downloads/distilgpt2}" \
  --facts "${NEURALDB_FACTS:-data/neuraldb/counterfact_mini.json}" \
  --output-dir "${NEURALDB_OUTPUT_DIR:-outputs/neuraldb_counterfact_mini}" \
  --experiment "${NEURALDB_EXPERIMENT:-counterfact_mini}" \
  --limit "${NEURALDB_LIMIT:-8}" \
  --layer "${NEURALDB_LAYER:-3}" \
  --gamma "${NEURALDB_GAMMA:-0.65}" \
  --steps "${NEURALDB_STEPS:-35}" \
  --lr "${NEURALDB_LR:-0.08}" \
  --kl-weight "${NEURALDB_KL_WEIGHT:-0.05}" \
  --prefix-count "${NEURALDB_PREFIX_COUNT:-4}"
