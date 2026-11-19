#!/usr/bin/env bash
# A1 lambda selection: all candidate lambdas (and lambda = 0, the M-Attack re-implementation check) on the
# 20 lambda-selection pairs, sequentially on one GPU. Usage: GPU=3 bash experiments/main/run_a1_select.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${PROXYGATE_WORK:?}"; PY="${PYTHON:-python}"
for lam in 0 0.0003 0.001 0.003 0.01 0.03; do
  CUDA_VISIBLE_DEVICES=${GPU:-0} "$PY" "$REPO/experiments/main/a1_adaptive.py" --subset lambda_select --lam "$lam"
done
