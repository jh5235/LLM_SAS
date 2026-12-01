#!/usr/bin/env bash
# usage: bash training/train.sh [B_shaped|A_clean|B_lora16|B_lora64] [extra train_ft.py args]
# B_shaped = submitted model (PESQ-shaped target, full fine-tuning). Output: $WORK/runs/<variant>/g_best
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); WORK=${WORK:-$REPO/work}; STEPS=${STEPS:-40000}
: "${DATA_ROOT:?set DATA_ROOT to the challenge data folder (train/, validation/)}"
V=${1:-B_shaped}; shift || true
case $V in
  B_shaped) X=(--target_dir "$WORK/dataset/clean_shaped") ;;
  A_clean)  X=() ;;
  B_lora16) X=(--target_dir "$WORK/dataset/clean_shaped" --lora 16 --lr 5e-4) ;;
  B_lora64) X=(--target_dir "$WORK/dataset/clean_shaped" --lora 64 --lr 5e-4) ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
python "$REPO/training/train_ft.py" --data "$WORK/dataset" "${X[@]}" \
  --val_clean "$DATA_ROOT/validation/clean" --val_noisy "$DATA_ROOT/validation/noisy" \
  --pb_clean "$WORK/pseudo_babble6/clean" --pb_noisy "$WORK/pseudo_babble6/noisy" \
  --max_steps "$STEPS" --disc_warm 2000 --val_every 2500 --out "$WORK/runs/$V" "$@"
