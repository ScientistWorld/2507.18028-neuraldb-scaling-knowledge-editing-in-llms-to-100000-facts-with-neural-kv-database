#!/bin/bash
# Evaluate method outputs on the visible train slice and write scoring/scores_train.json.
#
# This script is method-agnostic: it reads prediction artifacts emitted by method
# runs and calls only eval/train/ code.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

INPUT="${1:-outputs}"
python eval/train/evaluate.py --input "$INPUT" --scores scoring/scores_train.json
