#!/bin/bash
# Download all datasets, pretrained models, and external resources.
#
# Estimated download size: ~350 MB
# Estimated disk usage after extraction: ~360 MB

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/distilgpt2/config.json ]; then
  mkdir -p data/downloads/distilgpt2
  huggingface-cli download distilgpt2 \
    --local-dir data/downloads/distilgpt2 \
    --local-dir-use-symlinks False
fi
