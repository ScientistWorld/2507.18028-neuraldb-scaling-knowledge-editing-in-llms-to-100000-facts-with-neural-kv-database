#!/bin/bash
# Iteration-11 test-side rescoring after the hidden-prompt cleanup (no retraining).
set -euo pipefail
cd /home/user
bash redteam/v2/rescore_test.sh
