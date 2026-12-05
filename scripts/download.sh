#!/bin/bash
# Download the public artifacts the methods need into data/downloads/ (idempotent).
#
#   data/downloads/distilgpt2/       base model (HF distilbert/distilgpt2, pinned revision;
#                                    the evaluators check these files' SHA-256)
#   data/downloads/wikitext-2-raw/   generic text (key statistics for the linear
#                                    locate-and-edit baselines and for calibration)
#
# Estimated download size: ~360 MB.
#
# CounterFact and LAMBADA are deliberately NOT fetched here: the raw files contain
# the hidden test prompts.  The gym's split files derived from them are committed
# (data/neuraldb/, eval/train/data/, eval/test/data/); to rebuild them from the
# public URLs run `python eval/test/build_split.py`, which downloads into a
# temporary directory.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

DISTILGPT2_REVISION=2290a62682d06624634c1f46a6ad5be0f47f38aa
mkdir -p data/downloads/distilgpt2
for f in config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json; do
  if [ ! -s "data/downloads/distilgpt2/$f" ]; then
    curl -L --fail "https://huggingface.co/distilbert/distilgpt2/resolve/${DISTILGPT2_REVISION}/$f" \
      -o "data/downloads/distilgpt2/$f"
  fi
done

if [ ! -e data/downloads/wikitext-2-raw/wiki.train.raw ]; then
  tmpzip="$(mktemp -d)/wikitext-2-raw-v1.zip"
  curl -L --fail https://wikitext.smerity.com/wikitext-2-raw-v1.zip -o "$tmpzip"
  "${PYTHON:-python3}" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$tmpzip" data/downloads
  rm -f "$tmpzip"
fi

echo "downloads complete"
