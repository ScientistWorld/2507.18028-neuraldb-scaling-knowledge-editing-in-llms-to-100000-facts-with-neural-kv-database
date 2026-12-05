#!/bin/bash
# Baselines -> outputs/{pre_edit,memit,alphaedit}/.  Run scripts/method.sh first:
# the linear locate-and-edit baselines (MEMIT, AlphaEdit closed forms) reuse the
# NeuralDB keys/residuals cached in checkpoints/ (same K1, R1, as in the paper's Sec. 3).

set -euo pipefail

cd "$(dirname "$0")/.."

LAYER="${NEURALDB_LAYER:-__LAYER__}"
KR="checkpoints/neuraldb_kr_L${LAYER}_s0_st20_lr0.5_wd0.5_cl0.75_kl0.0625.pt"

python baseline/run_pre_edit.py --output-root outputs/pre_edit
for m in memit alphaedit; do
  python baseline/run_linear_edit.py --method "$m" --kr-cache "$KR" \
    --experiment counterfact_2k=data/neuraldb/requests_counterfact_2k.json \
    --experiment counterfact_10k=data/neuraldb/requests_counterfact_10k.json \
    --output-root "outputs/$m"
done
