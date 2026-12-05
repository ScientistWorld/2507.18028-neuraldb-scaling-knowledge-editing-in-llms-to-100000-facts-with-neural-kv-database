#!/bin/bash
# Iteration-11 hardening job 2: better-variant families (train-selected), AlphaEdit
# null-space sweep, and rescoring of everything with the final evaluator code.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python redteam/v2/driver2.py
