#!/bin/bash
# Evaluate method outputs and write scoring/scores.json.
#
# This script is method-agnostic: it reads the artifact emitted by a method run
# and calls only eval/ code.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

INPUT="${1:-outputs/neuraldb_counterfact_mini/predictions.json}"
python eval/evaluate_neuraldb_outputs.py --input "$INPUT" --scores scoring/scores.json
