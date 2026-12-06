#!/usr/bin/env bash
# 1차 실험 (2026-12-03): Predictor, Zeroth-Korean(HF 미러) + 잡음 100% noise_known (MUSAN 도착 전).
# README 구성(known 50% / MUSAN 50%)과 다르다. 끝나면 처음 보는 잡음(unseen)까지 평가.
#   setsid nohup bash run_exp1.sh > runs_exp1.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
PY=~/.conda/envs/se/bin/python
NAME=exp1_known
DL=data/external/dl

echo "[$(date +%T)] 준비 대기: Zeroth 다운로드, pyarrow, 속도 측정 종료"
until [ -f $DL/zeroth_hf/DONE ] && $PY -c "import pyarrow" 2>/dev/null \
      && ! pgrep -f "runs_bench/bench.sh" >/dev/null; do sleep 10; done

if [ ! -f data/external/zeroth/.done ]; then
  echo "[$(date +%T)] Zeroth parquet -> 오디오 파일"
  $PY $DL/zeroth_from_parquet.py $DL/zeroth_hf data/external/zeroth || exit 1
  touch data/external/zeroth/.done
fi
echo "[$(date +%T)] Zeroth 파일 수: $(find data/external/zeroth -type f \( -name '*.flac' -o -name '*.wav' \) | wc -l)"

echo "[$(date +%T)] 학습 시작 -> runs/$NAME"
$PY train.py \
  --speech_dirs data/external/zeroth \
  --noise_dirs data/external/noise_known \
  --known_noise_dirs data/external/noise_known \
  --out runs/$NAME
rc=$?
echo "[$(date +%T)] 학습 종료 (exit $rc)"
[ $rc -eq 0 ] || exit $rc

# 처음 보는 잡음: 원본 대 학습 가중치 (check_structures는 <runs>/base/best.pt를 읽는다)
E=runs/eval_$NAME
mkdir -p "$E/base" && cp "runs/$NAME/best.pt" "$E/base/best.pt"
{
  echo "[원본]"; $PY check_structures.py --original --only predictor --limit 0 --test_dir data/external/unseen
  echo "[학습]"; $PY check_structures.py --runs "$E" --only predictor --limit 0 --test_dir data/external/unseen
} | tee "runs/$NAME/unseen.txt"
echo "[$(date +%T)] 완료"
