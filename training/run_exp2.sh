#!/usr/bin/env bash
# 2차 실험 (2026-12-03): MetricGAN 판별자 추가 + lr 1e-5. 데이터는 1차와 동일(Zeroth + noise_known 100%)해 손실 효과만 비교.
#   bash run_exp2.sh <이름> <metric_weight>
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
PY=~/.conda/envs/se/bin/python
NAME=$1; W=$2
$PY train.py --speech_dirs data/external/zeroth --noise_dirs data/external/noise_known \
  --known_noise_dirs data/external/noise_known --out runs/$NAME \
  --lr 1e-5 --metric_weight "$W" --d_warmup 500 --workers 6 ${EXTRA:-}
rc=$?; echo "[$(date +%T)] 학습 종료 (exit $rc)"; [ $rc -eq 0 ] || exit $rc
E=runs/eval_$NAME; mkdir -p "$E/base" && cp "runs/$NAME/best.pt" "$E/base/best.pt"
{ echo "[원본]"; $PY check_structures.py --original --only predictor --limit 0 --test_dir data/external/unseen
  echo "[학습]"; $PY check_structures.py --runs "$E" --only predictor --limit 0 --test_dir data/external/unseen
} | tee "runs/$NAME/unseen.txt"
