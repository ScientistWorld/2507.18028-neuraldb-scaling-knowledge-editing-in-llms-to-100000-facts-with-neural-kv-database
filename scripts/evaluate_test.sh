#!/bin/bash
# Hidden test slice: score every method directory under outputs/ and write
# scoring/scores_test.json (rewritten from scratch on every run).
#
# Runs with no arguments.  Method-agnostic: for each outputs/<method>/<experiment>/
# it applies the declarative edit artifact (edit.json + safetensors) to the fixed
# base model and computes all metrics itself from its own forward passes on
# held-out prompts kept in eval/test/data/.  Calls only eval/test/ code.

set -euo pipefail

cd "$(dirname "$0")/.."

python eval/test/evaluate.py
