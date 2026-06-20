#!/bin/bash
# End-to-end reproduction script. Assumes scripts/download.sh has already
# populated data/downloads on an internet-enabled node.

set -euo pipefail

cd "$(dirname "$0")/.."

scripts/method.sh
scripts/evaluate.sh outputs/neuraldb_counterfact_mini/predictions.json
