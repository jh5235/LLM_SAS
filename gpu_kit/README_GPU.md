# GPU 학습 키트 (2차 챌린지)

목표: 템플릿이 맞지 않는 **NOISEX-92 잡음 파일**에서 현재 쓰는 신호처리(FINAL DSP, Validation NOISEX 52개 PESQ-WB **2.909**)를 넘는 딥러닝 모델을 만드는 것입니다. 학습이 끝나면 `runs/<이름>/best.pt`와 `config.json` 두 파일만 돌려주세요.

## 준비 (Linux 또는 Colab 권장, Windows는 PESQ 병렬 계산 때문에 비권장)

```bash
pip install -r requirements.txt          # torch는 CUDA 버전으로 설치
# 데이터 폴더(train/, validation/ 포함)를 이 폴더 안에 두거나 경로를 지정
export DATA_ROOT=/path/to/deep_learning_noise_reduction_challenge
```

## 실행 (GPU가 있으면 자동으로 사용)

1순위 — MP-SENet 원본 크기 + PESQ 판별기 + PESQ 성형 목표, NOISEX 전용:
```bash
python train.py --model mpsenet --kw '{"n_fft":400,"hop":100,"c":64,"blocks":4}' \
  --collection NOISEX-92 --target_shape 1 --metric 0.05 \
  --batch 4 --lr 5e-4 --steps 60000 --val_every 2000 --val_batch 4 --threads 8 --pesq_procs 8 \
  --out runs/mpsenet_noisex_shape
```

2순위 (비교용) — 같은 모델, 성형 없이 clean 목표:
```bash
python train.py --model mpsenet --kw '{"n_fft":400,"hop":100,"c":64,"blocks":4}' \
  --collection NOISEX-92 --metric 0.05 --batch 4 --lr 5e-4 --steps 60000 --val_every 2000 --val_batch 4 \
  --threads 8 --pesq_procs 8 --out runs/mpsenet_noisex
```

- 매 `val_every` step마다 Validation NOISEX 52개의 PESQ-WB를 `runs/<이름>/log.jsonl`에 기록하고 최고점 가중치를 `best.pt`에 저장합니다. 비교 기준은 **2.909**입니다.
- 끊겨도 같은 명령을 다시 실행하면 `ckpt.pt`에서 이어서 학습합니다.
- GPU 메모리가 부족하면 `--batch 2`, 시간이 부족하면 `--steps`를 줄이세요(코사인 스케줄이 steps에 맞춰짐).
- 학습 데이터는 Train 1,296쌍만 씁니다(잡음과 음성을 매번 새로 섞음). Validation은 가중치 선택에만 씁니다.

## 옵션 설명
- `--target_shape 1`: 목표를 400 Hz 고역통과 + 625 Hz 위 −29 dB로 성형한 clean으로 둡니다. PESQ-WB가 대역별 선형 필터링을 보상하는 성질을 이용한 것으로, CPU 실험에서 같은 성형만으로 NOISEX 점수가 2.17 → 2.83으로 올랐습니다.
- `--metric 0.05`: 배치마다 실제 PESQ를 계산해 판별기를 학습하고, 모델이 PESQ가 높은 쪽으로 가도록 하는 손실(CMGAN/MP-SENet 방식)입니다.
