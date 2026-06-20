#!/bin/bash
# Run the unedited-model baseline and score it through the common evaluator.

set -euo pipefail

cd "$(dirname "$0")/.."

python baseline/run_pre_edit.py \
  --model-path data/downloads/distilgpt2 \
  --facts data/neuraldb/counterfact_mini.json \
  --output-dir outputs/pre_edit_counterfact_mini \
  --limit "${NEURALDB_LIMIT:-8}"

scripts/evaluate.sh outputs/pre_edit_counterfact_mini/predictions.json
