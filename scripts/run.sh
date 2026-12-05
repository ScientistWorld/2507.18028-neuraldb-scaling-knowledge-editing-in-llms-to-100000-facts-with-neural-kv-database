#!/bin/bash
# Iteration-11 hardening job: hyper-parameter selection on the train slice, reference +
# baselines, honest variants and shortcuts, all scored through the gym's evaluators.
set -euo pipefail
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', 'transformers', transformers.__version__)"
python redteam/v2/driver.py
