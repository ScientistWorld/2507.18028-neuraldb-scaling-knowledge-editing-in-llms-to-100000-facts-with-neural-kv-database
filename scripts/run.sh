#!/bin/bash
# Job script executed by the scheduler inside the compute container.

set -euo pipefail

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

scripts/reproduce.sh
python validate.py --compare
