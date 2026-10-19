#!/usr/bin/env bash
# Generate M-Attack adversarial images with the UNMODIFIED official code at its default targeted
# setting (config/ensemble_3models.yaml: eps=16/255, alpha=1, 300 steps, fgsm, B16+B32+Laion,
# source+target crops). The (clean, target) pairs are split into contiguous shards of M-Attack's
# own lexicographic order (symlinks), so every shard reproduces the original pairing.
#
# Usage: bash experiments/gen_mattack.sh "0 1 3 4"     # GPU ids, one shard per GPU
# Environment:
#   PROXYGATE_WORK  work directory (default: <repo>/work); outputs go to $PROXYGATE_WORK/mattack_out
#   MATTACK_DIR     M-Attack checkout (default: $PROXYGATE_WORK/M-Attack; cloned at the pinned commit if missing)
#   PYTHON          interpreter to run M-Attack with (default: python)
#   DRY_RUN=1       build the shards and print the commands without launching them
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUS=(${1:-0})
WORK="${PROXYGATE_WORK:-work}"
case "$WORK" in /*) ;; *) WORK="$REPO/$WORK" ;; esac
MA="${MATTACK_DIR:-$WORK/M-Attack}"
PY="${PYTHON:-python}"
OUT="$WORK/mattack_out"
SH="$WORK/mattack_shards"
COMMIT=9e0cc64a22dff799fa84c12a4e51934d1e849e29
N=${#GPUS[@]}

if [ ! -d "$MA/.git" ]; then
  git clone -q https://github.com/VILA-Lab/M-Attack "$MA"
  git -C "$MA" checkout -q "$COMMIT"
fi
HEAD_COMMIT=$(git -C "$MA" rev-parse HEAD)
[ "$HEAD_COMMIT" = "$COMMIT" ] || echo "WARNING: M-Attack is at $HEAD_COMMIT; the pilot used $COMMIT" >&2
mkdir -p "$OUT" "$WORK/logs"
echo "$HEAD_COMMIT" > "$OUT/mattack_commit.txt"

mapfile -t CLEAN < <(ls "$MA/resources/images/bigscale/nips17" | LC_ALL=C sort)
mapfile -t TGT < <(ls "$MA/resources/images/target_images/1" | grep -iE '\.(jpg|jpeg|png)$' | LC_ALL=C sort)
TOTAL=${#CLEAN[@]}
PER=$(( (TOTAL + N - 1) / N ))
: > "$OUT/commands.txt"
[ "${DRY_RUN:-0}" = 1 ] || date +%s > "$OUT/launch_time.txt"
for s in $(seq 0 $((N - 1))); do
  rm -rf "${SH:?}/shard$s" && mkdir -p "$SH/shard$s/clean/nips17" "$SH/shard$s/tgt/1"
  lo=$((s * PER)); hi=$(( lo + PER < TOTAL ? lo + PER : TOTAL ))
  for i in $(seq $lo $((hi - 1))); do
    ln -s "$MA/resources/images/bigscale/nips17/${CLEAN[$i]}" "$SH/shard$s/clean/nips17/${CLEAN[$i]}"
    ln -s "$MA/resources/images/target_images/1/${TGT[$i]}" "$SH/shard$s/tgt/1/${TGT[$i]}"
  done
  n=$((hi - lo))
  cmd="python generate_adversarial_samples.py data.cle_data_path=$SH/shard$s/clean data.tgt_data_path=$SH/shard$s/tgt data.num_samples=$n data.output=$OUT/shard$s hydra.run.dir=$OUT/hydra/shard$s"
  echo "CUDA_VISIBLE_DEVICES=${GPUS[$s]} WANDB_MODE=disabled $cmd   # (cwd: $MA)" >> "$OUT/commands.txt"
  [ "${DRY_RUN:-0}" = 1 ] && continue
  (cd "$MA" && CUDA_VISIBLE_DEVICES=${GPUS[$s]} WANDB_MODE=disabled nohup "$PY" ${cmd#python } > "$WORK/logs/mattack_shard$s.log" 2>&1 &)
done
cat "$OUT/commands.txt"
