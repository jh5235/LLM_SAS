#!/usr/bin/env bash
# 3차 실험 (2026-12-04): 데이터 구성 변경, 손실은 기본(HybridLoss, 판별자 없음), lr 1e-5.
#   음성: Zeroth 50% + 과제 train clean 50%
#   잡음: Zeroth 겹친 babble 20% + 과제 잡음 88종 35% + 외부(MUSAN noise 930 + 과제 미사용 원본 20) 45%
#   선택: 과제 validation과 unseen(holdout 잡음 7종)의 평균 PESQ. 두 세트 모두 학습 화자/잡음과 겹치지 않음.
#   bash run_exp3.sh <이름>
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
PY=~/.conda/envs/se/bin/python
NAME=${1:-exp3_data}
$PY train.py --speech_dirs data/external/zeroth --speech2_dirs data/challenge/train/clean --speech2_ratio 0.5 \
  --noise_dirs data/external/musan/noise data/external/noise_other \
  --known_noise_dirs data/external/noise_task --known_ratio 0.35 --babble_ratio 0.2 \
  --val_dir data/challenge/validation data/external/unseen \
  --test_dir data/challenge/validation data/external/unseen \
  --out runs/$NAME --lr 1e-5 --epochs 30 --patience 8 --workers 8 ${EXTRA:-}
rc=$?; echo "[$(date +%T)] 학습 종료 (exit $rc)"; exit $rc
