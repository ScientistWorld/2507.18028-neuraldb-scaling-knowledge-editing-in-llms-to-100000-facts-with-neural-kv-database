#!/bin/bash
# Reference method: NeuralDB edit artifacts for both experiments -> outputs/neuraldb/.
# Layer and gamma were selected on the train slice (see HARDENING.md / briefing/method.md).

set -euo pipefail

cd "$(dirname "$0")/.."

python method/run_neuraldb.py \
  --layer "${NEURALDB_LAYER:-__LAYER__}" \
  --gamma "${NEURALDB_GAMMA:-__GAMMA__}" \
  --seed "${NEURALDB_SEED:-0}" \
  --experiment counterfact_2k=data/neuraldb/requests_counterfact_2k.json \
  --experiment counterfact_10k=data/neuraldb/requests_counterfact_10k.json \
  --output-root outputs/neuraldb
