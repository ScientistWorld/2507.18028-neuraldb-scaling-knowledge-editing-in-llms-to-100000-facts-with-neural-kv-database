#!/bin/bash
# Baselines -> outputs/{pre_edit,memit,alphaedit}/.  Run scripts/method.sh first:
# the linear locate-and-edit baselines (MEMIT, AlphaEdit closed forms) reuse the
# NeuralDB keys/residuals cached in checkpoints/ (same K1, R1, as in the paper's Sec. 3).

set -euo pipefail

cd "$(dirname "$0")/.."

LAYER="${NEURALDB_LAYER:-2}"
KR="checkpoints/neuraldb_kr_L${LAYER}_s0_st20_lr0.5_wd0.5_cl0.75_kl0.0625.pt"

python baseline/run_pre_edit.py --output-root outputs/pre_edit
EXPS=(--experiment counterfact_2k=data/neuraldb/requests_counterfact_2k.json
      --experiment counterfact_10k=data/neuraldb/requests_counterfact_10k.json)
# Regularisers selected on the train slice (counterfact_2k composite), see HARDENING.md:
#   MEMIT lambda 5000 (grid 50..20000); AlphaEdit tau 2e-5, L2 1 (grid tau 2e-5..2e-2, L2 1/10).
python baseline/run_linear_edit.py --method memit --kr-cache "$KR" --mom2-weight 5000 \
  "${EXPS[@]}" --output-root outputs/memit
python baseline/run_linear_edit.py --method alphaedit --kr-cache "$KR" --l2 1 --nullspace-threshold 2e-5 \
  "${EXPS[@]}" --output-root outputs/alphaedit
