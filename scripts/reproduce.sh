#!/bin/bash
# End-to-end reproduction script. Assumes scripts/download.sh has already
# populated data/downloads on an internet-enabled node.

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

scripts/run.sh
