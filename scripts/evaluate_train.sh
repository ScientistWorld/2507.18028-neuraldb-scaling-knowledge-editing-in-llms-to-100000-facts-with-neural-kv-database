#!/bin/bash
# Visible train slice: score every method directory under outputs/ and write
# scoring/scores_train.json (rewritten from scratch on every run).
#
# Same artifact interface and metrics as the hidden test; the train-slice records
# and their prompts are public (data/neuraldb/dev_prompts.json).  Calls only
# eval/train/ code.

set -euo pipefail

cd "$(dirname "$0")/.."

python eval/train/evaluate.py
