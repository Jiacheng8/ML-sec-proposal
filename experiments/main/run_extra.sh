#!/usr/bin/env bash
# Additional experiments, after the attacks launched by hand (eps 4/8 on core, screenshots) finish.
# Detached from any interactive session; GPUs 0-3 only.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PROXYGATE_WORK=${PROXYGATE_WORK:?}
PY=${PYTHON:?}
log() { echo "[$(date '+%F %T')] $*"; }
SCR=$PROXYGATE_WORK/data/main/screens/attack_pairs.txt

while pgrep -f "x_ablation.py" >/dev/null; do sleep 30; done
log "LLaVA descriptions on GPU 0"
CUDA_VISIBLE_DEVICES=0 "$PY" experiments/main/m2_caption.py --config configs/main_llava.yaml --core \
  --only target clean mattack foa a1_core_lam0.0003 &
PL=$!
while pgrep -f "mattack_screens" >/dev/null; do sleep 30; done
log "screenshots: collect + evaluate on GPU 1"
"$PY" experiments/main/m0_collect_adv.py --attack mattack_screens --pairs-file "$SCR"
CUDA_VISIBLE_DEVICES=1 "$PY" experiments/main/x_screens.py evaluate
while pgrep -f "mattack_eps" >/dev/null; do sleep 30; done
log "eps attacks: collect, describe (Qwen), score"
for e in 4 8; do "$PY" experiments/main/m0_collect_adv.py --attack mattack_eps$e; done
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m2_caption.py --only mattack_eps4 mattack_eps8
CUDA_VISIBLE_DEVICES=2 "$PY" experiments/main/m1_detect.py
wait $PL
log "judge (unprocessed descriptions only): Qwen eps sets, then LLaVA"
"$PY" experiments/main/m4_judge.py --conds none
"$PY" experiments/main/m4_judge.py --config configs/main_llava.yaml --conds none
CUDA_VISIBLE_DEVICES=0 "$PY" experiments/main/m3_end_to_end.py --config configs/main_llava.yaml
"$PY" experiments/main/x_analysis.py
log EXTRA_DONE
