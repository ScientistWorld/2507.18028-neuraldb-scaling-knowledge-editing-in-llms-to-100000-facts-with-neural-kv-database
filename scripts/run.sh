#!/bin/bash
# Iteration-11 hardening job 3: whitened-gate variant families (train-selected)
# scored on train and test.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python redteam/v2/driver3.py
