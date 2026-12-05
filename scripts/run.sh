#!/bin/bash
# Iteration-11 smoke job: tiny end-to-end run of every code path.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
SMOKE=40 python redteam/v2/driver.py
