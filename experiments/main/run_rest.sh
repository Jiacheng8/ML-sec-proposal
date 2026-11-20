#!/usr/bin/env bash
# Rest of the main evaluation, detached from any interactive session (GPUs 0-3 only).
# 1. A1 on the core pairs at the three most effective lambdas (selection: proxy ASR through the gate on the
#    20 selection pairs: 1e-3 65%, 3e-4 60%, 3e-3 50%); 2. after A0 finishes: collect, captions, detection;
# 3. after A1 finishes: A1 captions, detection, GPT-4o judge (hard budget in configs/main.yaml), end to end;
# 4. latency on an idle GPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PROXYGATE_WORK=${PROXYGATE_WORK:?}
PY=${PYTHON:?}
a1() { CUDA_VISIBLE_DEVICES=$1 "$PY" experiments/main/a1_adaptive.py --subset core --lam "$2" > "$PROXYGATE_WORK/logs/a1_core_lam$2.log" 2>&1; }
log() { echo "[$(date '+%F %T')] $*"; }

log "A1 core lambda=0.001 on GPU 3"; a1 3 0.001 & P3=$!
while pgrep -f generate_adversarial_samples >/dev/null; do sleep 60; done
log "A0 finished; collecting"
for a in mattack foa; do "$PY" experiments/main/m0_collect_adv.py --attack $a; done
log "A1 core lambda=0.0003 on GPU 0, lambda=0.003 on GPU 1"; a1 0 0.0003 & P0=$!; a1 1 0.003 & P1=$!
log "captions for A0 on GPU 2"; CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m2_caption.py --only target clean mattack foa
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m1_detect.py
wait $P0 $P1 $P3
log "A1 finished; captions, detection, judge, end to end"
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m2_caption.py
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m1_detect.py
"$PY" experiments/main/m4_judge.py
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m3_end_to_end.py
log "latency on idle GPU 2"; CUDA_VISIBLE_DEVICES=2 "$PY" experiments/p3_latency.py --config configs/main.yaml --limit 100
log ALL_DONE
