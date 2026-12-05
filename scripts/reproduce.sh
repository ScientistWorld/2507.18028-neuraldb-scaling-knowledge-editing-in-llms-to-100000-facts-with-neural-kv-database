#!/bin/bash
# End-to-end reproduction (after scripts/download.sh on an internet node).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run.sh
