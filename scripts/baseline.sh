#!/bin/bash
# Run the unedited-model baseline and score it through the common evaluator.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

python baseline/run_pre_edit.py \
  --model-path "${NEURALDB_MODEL_PATH:-data/downloads/distilgpt2}" \
  --facts "${NEURALDB_FACTS:-data/neuraldb/counterfact_mini.json}" \
  --output-dir "${NEURALDB_OUTPUT_DIR:-outputs/pre_edit_counterfact_mini}" \
  --experiment "${NEURALDB_EXPERIMENT:-counterfact_mini}" \
  --limit "${NEURALDB_LIMIT:-8}"

scripts/evaluate.sh "${NEURALDB_OUTPUT_DIR:-outputs/pre_edit_counterfact_mini}/predictions.json"
