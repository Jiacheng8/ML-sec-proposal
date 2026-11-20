#!/usr/bin/env bash
# Run an UNMODIFIED published attack (M-Attack or FOA-Attack, default config: eps=16/255, 300 steps,
# CLIP B/16 + B/32 + LAION ViT-g/14) on the main-evaluation test pairs.
#
# The pairs come from data/main/manifest.json (experiments/main/m0_prepare_split.py). Each shard holds
# symlinks to the ORIGINAL release files (the attack code does its own resize/crop); source and target
# are both linked under the source's stem, so the attack's lexicographic ImageFolder zip reproduces
# the manifest pairing.
#
# Usage: ATTACK=mattack|foa bash experiments/main/gen_attack.sh "0 1"      # GPU ids, one shard per GPU
# Environment:
#   PROXYGATE_WORK  work directory (required)
#   PYTHON          interpreter (default: python)
#   LIMIT=N         only the first N pairs (sanity run; outputs go to <attack>_sanityN)
#   SUBSET=core     only the core pairs of the manifest
#   PAIRS_FILE=f    instead of the manifest: lines "<source path> <target path> <output name>"
#   RUN_NAME=name   output name (default: <attack>, or <attack>_sanityN with LIMIT)
#   EXTRA="..."     extra hydra overrides (e.g. optim.epsilon=4); needs LIMIT or RUN_NAME
#   DRY_RUN=1       build shards and print commands without launching
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${PROXYGATE_WORK:?set PROXYGATE_WORK}"
WORK="$PROXYGATE_WORK"
ATTACK="${ATTACK:?set ATTACK=mattack or ATTACK=foa}"
GPUS=(${1:-0})
PY="${PYTHON:-python}"
N=${#GPUS[@]}
case "$ATTACK" in
  mattack) DIR="$WORK/M-Attack"; COMMIT=9e0cc64a22dff799fa84c12a4e51934d1e849e29; SCRIPT=generate_adversarial_samples.py ;;
  foa)     DIR="$WORK/FOA-Attack"; COMMIT=6aa9ad463a1e812b7f77ff2e5c4b1712e7c78c4b; SCRIPT=generate_adversarial_samples_foa_attack.py
           [ -d "$DIR/.git" ] || git clone -q https://github.com/jiaxiaojunQAQ/FOA-Attack "$DIR" ;;
  *) echo "unknown ATTACK=$ATTACK" >&2; exit 1 ;;
esac
git -C "$DIR" checkout -q "$COMMIT"
[ -z "$(git -C "$DIR" status --porcelain --untracked-files=no)" ] || { echo "$DIR has local modifications" >&2; exit 1; }
if [ -n "${EXTRA:-}" ] && [ -z "${LIMIT:-}${RUN_NAME:-}" ]; then echo "EXTRA overrides need LIMIT or RUN_NAME" >&2; exit 1; fi

NAME="${RUN_NAME:-$ATTACK${LIMIT:+_sanity$LIMIT}}"
OUT="$WORK/attack_out/$NAME"; SH="$WORK/attack_shards/$NAME"
SRC="$WORK/M-Attack/resources/images/bigscale_1000/nips17"; TGT="$WORK/M-Attack/resources/images/target_images_1000/1"
mkdir -p "$OUT" "$WORK/logs"
echo "$COMMIT" > "$OUT/commit.txt"

if [ -n "${PAIRS_FILE:-}" ]; then
  mapfile -t PAIRS < "$PAIRS_FILE"
else
  mapfile -t PAIRS < <("$PY" -c "
m=__import__('json').load(open('$WORK/data/main/manifest.json'))
ps=[r for r in m['pairs'] if '${SUBSET:-all}' != 'core' or r['core']][:int('${LIMIT:-0}') or None]
for r in ps: print('$SRC/'+r['source_file'], '$TGT/'+r['target_file'], r['name'])")
fi
TOTAL=${#PAIRS[@]}
PER=$(( (TOTAL + N - 1) / N ))
: > "$OUT/commands.txt"
[ "${DRY_RUN:-0}" = 1 ] || date +%s > "$OUT/launch_time.txt"
for s in $(seq 0 $((N - 1))); do
  rm -rf "${SH:?}/shard$s" && mkdir -p "$SH/shard$s/clean/nips17" "$SH/shard$s/tgt/1"
  lo=$((s * PER)); hi=$(( lo + PER < TOTAL ? lo + PER : TOTAL ))
  for i in $(seq $lo $((hi - 1))); do
    read -r sp tp name <<< "${PAIRS[$i]}"
    stem="${name%.*}"
    ln -s "$sp" "$SH/shard$s/clean/nips17/$stem.png"
    ln -s "$tp" "$SH/shard$s/tgt/1/$stem.${tp##*.}"
  done
  n=$((hi - lo))
  cmd="python $SCRIPT data.cle_data_path=$SH/shard$s/clean data.tgt_data_path=$SH/shard$s/tgt data.num_samples=$n data.output=$OUT/shard$s hydra.run.dir=$OUT/hydra/shard$s ${EXTRA:-}"
  echo "CUDA_VISIBLE_DEVICES=${GPUS[$s]} WANDB_MODE=disabled $cmd   # (cwd: $DIR)" >> "$OUT/commands.txt"
  [ "${DRY_RUN:-0}" = 1 ] && continue
  # exec: no lingering subshell keeps this script's stdout open
  (cd "$DIR" && CUDA_VISIBLE_DEVICES=${GPUS[$s]} WANDB_MODE=disabled exec nohup "$PY" ${cmd#python } \
     > "$WORK/logs/${NAME}_shard$s.log" 2>&1 < /dev/null &)
done
cat "$OUT/commands.txt"
