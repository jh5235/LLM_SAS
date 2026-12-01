#!/usr/bin/env bash
# 60k training mixtures (VoiceBank+DEMAND format) + PESQ-shaped targets + pseudo-new-noise evaluation set.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd); WORK=${WORK:-$REPO/work}
: "${DATA_ROOT:?set DATA_ROOT to the challenge data folder (train/, validation/)}"
EXT=${EXT:-$WORK/ext/curated}
mkdir -p "$WORK"
python "$REPO/training/make_dataset.py" --data "$DATA_ROOT" --out "$WORK/dataset" \
  --ext_noise "$EXT/esc50" "$EXT/vocalsound" "$EXT/demand" --n 60000 --seg 2.0 --p_ext 0.45 --p_babble 0.2
python "$REPO/training/make_shaped.py" "$WORK/dataset/clean" "$WORK/dataset/clean_shaped"
python "$REPO/training/make_pseudo_babble.py" --data "$DATA_ROOT" --out "$WORK/pseudo_babble6"
