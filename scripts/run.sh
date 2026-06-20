#!/bin/bash
# Job script executed by the scheduler inside the compute container.

set -euo pipefail

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

rm -rf outputs/sweep_neuraldb_counterfact_mini
mkdir -p outputs/sweep_neuraldb_counterfact_mini

RUN_DIRS=()
for layer in 2 3 4; do
  for gamma in 0.65 0.75 0.85; do
    out="outputs/sweep_neuraldb_counterfact_mini/l${layer}_g${gamma}"
    python method/run_neuraldb.py \
      --model-path data/downloads/distilgpt2 \
      --facts data/neuraldb/counterfact_mini.json \
      --output-dir "$out" \
      --limit 8 \
      --layer "$layer" \
      --gamma "$gamma" \
      --steps 60 \
      --lr 0.08 \
      --kl-weight 0.05
    RUN_DIRS+=("$out")
  done
done

python eval/select_best.py "${RUN_DIRS[@]}" --scores scoring/scores.json --best-dir outputs/neuraldb_counterfact_mini
python validate.py --compare
