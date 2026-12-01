#!/usr/bin/env bash
# usage: bash evaluation/evaluate.sh [checkpoint] [name]
# Enhances real Validation and the pseudo-new-noise set, then scores PESQ-WB -> $WORK/eval/<name>/{val,pseudo_babble}.csv
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); WORK=${WORK:-$REPO/work}
: "${DATA_ROOT:?set DATA_ROOT to the challenge data folder (train/, validation/)}"
CKPT=${1:-$REPO/weights/B_shaped/g_best}; NAME=${2:-B_shaped}; OUT="$WORK/eval/$NAME"
python "$REPO/inference.py" --checkpoint_file "$CKPT" --input "$DATA_ROOT/validation/noisy" --output "$OUT/val"
python "$REPO/inference.py" --checkpoint_file "$CKPT" --input "$WORK/pseudo_babble6/noisy" --output "$OUT/pseudo_babble"
python "$REPO/evaluation/eval_pesq.py" --data "$DATA_ROOT" --out "$OUT/val" --csv "$OUT/val.csv"
python "$REPO/evaluation/eval_pesq.py" --clean "$WORK/pseudo_babble6/clean" --out "$OUT/pseudo_babble" --csv "$OUT/pseudo_babble.csv"
