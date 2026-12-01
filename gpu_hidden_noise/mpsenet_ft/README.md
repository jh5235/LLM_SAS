# MP-SENet 미세조정 (GPU, 히든 새 잡음 대응)

`../kit/README_GPU.md`의 계획대로, DNS로 사전학습된 MP-SENet을 사람 소리 잡음이 섞인 데이터로 미세조정했습니다.
최종 추천 가중치는 **`weights/B_shaped/g_best`** (PESQ 성형 목표, 풀튜닝)입니다.

## 결과 (PESQ-WB, 각 164개)

| 시스템 | 실제 Validation | 가짜 새 잡음 (`make_pseudo_babble.py`) | 평균 |
|---|---|---|---|
| 잡음 그대로 | 1.395 | 1.337 | 1.366 |
| MP-SENet DNS 가중치 그대로 | 3.176 | 2.293 | 2.734 |
| 현재 제출본 (하이브리드) | 4.226 | 2.344 | 3.285 |
| (A) clean 목표 풀튜닝 | 3.304 | 2.720 | 3.012 |
| **(B) 성형 목표 풀튜닝** | **3.679** | **3.262** | **3.470** |
| (B) + LoRA r16 (학습 파라미터 4.4%) | 3.637 | 3.205 | 3.421 |
| (B) + LoRA r64 (학습 파라미터 16.4%) | 3.657 | 3.191 | 3.424 |

- (B)의 실제 Validation 그룹별 점수는 NOISEX-92 3.455, Nonspeech 3.782입니다.
- 성형 목표 때문에 (B)의 SNR은 약 2.3 dB입니다. (A)는 19.7 dB입니다. 보조 지표 표에 함께 적어야 합니다.
- **LoRA와 풀튜닝 비교** (같은 파일끼리 짝지은 차이, 95% 구간): LoRA − 풀튜닝 값은 다음과 같고, 네 경우 모두 풀튜닝이 유의하게 우세합니다.

  | | 실제 Validation | 가짜 새 잡음 |
  |---|---|---|
  | r16 | −0.041 ± 0.016 | −0.057 ± 0.016 |
  | r64 | −0.022 ± 0.013 | −0.071 ± 0.016 |

  - MP-SENet에서 LoRA가 붙는 층은 Linear, 어텐션, 1×1 Conv이고, 전체 파라미터의 약 12%입니다.
  - 파라미터의 53%인 GRU와 35%인 일반 Conv는 얼린 채로 남습니다.
- 가짜 새 잡음의 babble은 학습용 합성 babble과 같은 코퍼스(다른 화자)라서 점수가 낙관적일 수 있습니다.
- 파일별 점수는 `results/*/val.csv`와 `results/*/pseudo_babble.csv`에 있습니다.

## 학습 설정

- **사전학습 가중치**: [MP-SENet](https://github.com/yxlu-0102/MP-SENet) `best_ckpt/g_best_dns`, 커밋 `89932cf`, MIT 라이선스(`LICENSE_MP-SENet`).
- **환경**: NVIDIA RTX 5090 32GB 1장, PyTorch 2.13 (CUDA 13.0).
- **시간**: 40,000 step, step당 약 0.31 s로 변형당 약 3시간 27분.
- **최적화**: AdamW, lr 1e-4(LoRA는 5e-4), 1,000 step마다 ×0.99, 2초 구간, batch 4.
  - 처음 2,000 step은 PESQ 판별기만 학습합니다. DNS 공개본에는 판별기가 없기 때문입니다.
- **손실**: 공식 MP-SENet과 같습니다. 크기, 위상, 복소, 일관성, 시간 손실에 PESQ 판별기 0.05를 더합니다.
  - (B)는 목표를 `shaping.shape(clean, use_gate=False)`로 바꿨습니다.
  - 판별기는 PESQ(진짜 clean, 출력)를 학습합니다.
- **가중치 선택**: 2,500 step마다 두 평가셋을 잽니다. 평균이 가장 높은 시점의 가중치를 `g_best`로 저장합니다. (B)는 40k, (A)는 37.5k step이 선택됐습니다.
- **공식 코드와 다른 점**:
  - 공식 블록은 `MultiheadAttention(batch_first=False)`라서 배치 안 샘플끼리 어텐션이 섞입니다. 그래서 생성기를 샘플 하나씩 호출해 batch 1로 추론할 때와 같게 만들었습니다. 이렇게 하면 batch 4에서 나던 메모리 부족도 사라집니다.
  - 모델 코드(`models/`)는 수정하지 않아 사전학습 가중치의 의미가 그대로 유지됩니다.
  - 데이터를 읽을 때 librosa 대신 soundfile을 씁니다.
  - 저장소 배치에서 추론이 실행되지 않던 문제를 고쳤습니다.
    - 원인: 공식 코드의 `sys.path.append("..")` 때문에 상위 폴더의 CPU 키트 `models.py`가 MP-SENet `models/`를 가렸습니다.
    - 수정: 그 줄을 지우고(`inference.py`, `models/discriminator.py`) `models/__init__.py`를 추가했습니다.
  - 추론 입력 처리: 입력 폴더에서 `.wav` 파일만 처리합니다. 16 kHz mono가 아니면 오류를 냅니다.
    - 이 수정으로 결과는 바뀌지 않습니다. 수정 후 출력이 실험 때 출력과 바이트까지 같습니다.
- **`lora.py`**: `../kit/lora.py`에서 GPU에 올린 모델에 붙일 때 생기는 장치 불일치 버그만 고친 것입니다. A와 B를 원래 가중치와 같은 장치에 만듭니다.

## 학습 데이터 (`../kit/make_dataset.py`, 6만 개, 2초)

- **구성**: 챌린지 Train 음성·잡음, 합성 babble 20%(3–8명, 평가용 10명은 제외), 외부 사람 소리 잡음 45%.
- **외부 잡음** (`scripts/prep_ext.py`로 정리, 학습에만 사용):

  | 코퍼스 | 쓴 부분 | 라이선스 |
  |---|---|---|
  | [ESC-50](https://github.com/karolpiczak/ESC-50) | snoring, crying_baby, coughing, laughing, breathing, sneezing (240개) | CC BY-NC 3.0 |
  | [VocalSound](https://github.com/YuanGongND/vocalsound) 16 kHz | 6개 범주 각 400개 (2,400개) | CC BY-SA 4.0 |
  | [DEMAND](https://zenodo.org/records/1227121) 16 kHz | PCAFETER, PRESTO, OMEETING (10초 조각 1,440개) | CC BY-SA 3.0 |

- MUSAN, FSD50K, WHAM!, Zeroth-Korean은 다운로드 속도 문제로 쓰지 않았습니다.
- Hu 코퍼스 원본과 NOISEX-92 babble(히든 후보)은 쓰지 않았습니다.

## 재현

```bash
# scripts/는 학습 당시 폴더 배치 기준의 기록입니다:
#   gpu_kit/ (= ../kit), work/{MP-SENet(공식 저장소 + 이 폴더의 .py/models), dataset, pseudo_babble6, runs}, ext/curated
export DATA_ROOT=<챌린지 데이터 폴더>      # train/, validation/ 포함
bash scripts/prep.sh                       # 데이터셋 + 성형 목표 생성
bash scripts/run_all.sh                    # (B) → (A) 학습, 추론, 평가
bash scripts/run_lora.sh                   # LoRA r16, r64 비교

# 추론만 (gpu_hidden_noise/mpsenet_ft). 어느 폴더에서 실행해도 됨. config.json이 가중치 옆에 있어야 함
# 입력 폴더의 모든 WAV → 출력 폴더에 같은 이름·같은 길이·16 kHz mono PCM_16으로 저장
python inference.py --checkpoint_file weights/B_shaped/g_best --input_noisy_wavs_dir <noisy 폴더> --output_dir <출력 폴더>
```
