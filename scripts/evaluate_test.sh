#!/bin/bash
# Evaluate method outputs on the held-out test slice and write scoring/scores_test.json.
#
# This script is method-agnostic: it reads prediction artifacts emitted by method
# runs and calls only eval/test/ code. When train scores are present, the test
# scorer evaluates the same experiment/method result keys.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

INPUT="${1:-outputs}"
python eval/test/evaluate.py \
  --input "$INPUT" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
