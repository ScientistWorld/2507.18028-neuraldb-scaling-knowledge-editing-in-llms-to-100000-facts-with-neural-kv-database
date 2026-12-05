#!/bin/bash
# Rescore saved artifacts with the final evaluators (no retraining): the gym's reference
# outputs/ via the gym scripts, then the hardening variant and shortcut trees.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
cp scoring/scores_train.json scoring/scores_test.json redteam/v2/results/reference/
R=redteam/v2/results
python eval/test/evaluate.py --outputs checkpoints/v2/variant_outputs --scores $R/variants_test.json
python eval/train/evaluate.py --outputs checkpoints/v2/variant_outputs --scores $R/variants_train.json
python eval/test/evaluate.py --outputs checkpoints/v2/shortcut_outputs --scores $R/shortcuts_test.json
python eval/train/evaluate.py --outputs checkpoints/v2/shortcut_outputs --scores $R/shortcuts_train.json
python validate.py
python validate.py --post-design
