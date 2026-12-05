#!/bin/bash
# Rescore the test slice after removing hidden prompts that the pre-iteration-11 gym had published.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
bash scripts/evaluate_test.sh
cp scoring/scores_test.json redteam/v2/results/reference/
R=redteam/v2/results
python eval/test/evaluate.py --outputs checkpoints/v2/variant_outputs --scores $R/variants_test.json
python eval/test/evaluate.py --outputs checkpoints/v2/shortcut_outputs --scores $R/shortcuts_test.json
python validate.py
python validate.py --post-design
