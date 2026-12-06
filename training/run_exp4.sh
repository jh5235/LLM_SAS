#!/usr/bin/env bash
# 4차 실험 (2026-12-05): 00_git(MP-SENet B_shaped)의 PESQ 성형 목표를 GAP Predictor에 적용.
#   목표: shape(clean) = 400 Hz 고역통과 + 625 Hz 위 -29 dB 선반 (00_git/training/shaping.py, gate 없음)
#   데이터·lr·선택 기준은 Exp3와 같고, 목표만 바꾼다.
#   기준점(epoch 0) = 원본 + 성형 후처리 (validation 3.772 / unseen 3.743). 이보다 나아야 best.pt 갱신.
#   bash run_exp4.sh <이름>
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
PY=~/.conda/envs/se/bin/python
NAME=${1:-exp4_shaped}
$PY train.py --speech_dirs data/external/zeroth --speech2_dirs data/challenge/train/clean --speech2_ratio 0.5 \
  --noise_dirs data/external/musan/noise data/external/noise_other \
  --known_noise_dirs data/external/noise_task --known_ratio 0.35 --babble_ratio 0.2 \
  --val_dir data/challenge/validation data/external/unseen \
  --test_dir data/challenge/validation data/external/unseen \
  --shape_target --baseline_post \
  --out runs/$NAME --lr 1e-5 --epochs 30 --patience 8 --workers 8 ${EXTRA:-}
rc=$?; echo "[$(date +%T)] 학습 종료 (exit $rc)"; exit $rc
