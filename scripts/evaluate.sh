#!/bin/bash
# Development scorer: score every method under outputs/ on the visible train
# slice and write scoring/scores.json (same numbers as scores_train.json).

set -euo pipefail

cd "$(dirname "$0")/.."

python eval/train/evaluate.py --scores scoring/scores.json
