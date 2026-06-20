#!/bin/bash
# Download all datasets, pretrained models, and external resources.
#
# Estimated download size: ~395 MB
# Estimated disk usage after extraction: ~405 MB

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/distilgpt2/config.json ]; then
  mkdir -p data/downloads/distilgpt2
  huggingface-cli download distilgpt2 \
    --local-dir data/downloads/distilgpt2 \
    --local-dir-use-symlinks False
fi

if [ ! -e data/downloads/counterfact.json ]; then
  curl -L https://memit.baulab.info/data/dsets/counterfact.json \
    -o data/downloads/counterfact.json
fi

python data/prepare_counterfact.py \
  --input data/downloads/counterfact.json \
  --output data/neuraldb/counterfact_public_16.json \
  --limit 16

python data/prepare_counterfact.py \
  --input data/downloads/counterfact.json \
  --output data/neuraldb/counterfact_public_32.json \
  --limit 32
