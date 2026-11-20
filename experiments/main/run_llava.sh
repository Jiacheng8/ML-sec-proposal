#!/usr/bin/env bash
# Re-run of the LLaVA part of run_extra.sh (the first attempt ran out of memory while sharing GPU 0 with an attack).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PROXYGATE_WORK=${PROXYGATE_WORK:?}
PY=${PYTHON:?}
log() { echo "[$(date '+%F %T')] $*"; }
log "LLaVA descriptions on GPU 0"
CUDA_VISIBLE_DEVICES=0 "$PY" experiments/main/m2_caption.py --config configs/main_llava.yaml --core \
  --only target clean mattack foa a1_core_lam0.0003 || exit 1
log "judge"
"$PY" experiments/main/m4_judge.py --config configs/main_llava.yaml --conds none || exit 1
CUDA_VISIBLE_DEVICES=0 "$PY" experiments/main/m3_end_to_end.py --config configs/main_llava.yaml
"$PY" experiments/main/x_analysis.py
log LLAVA_DONE
