# 2026 신호 및 시스템 2차 챌린지: GAP-URGENet Predictor + PESQ 성형

공개된 GAP-URGENet의 **Predictor**(TF-GridNet, 22.1M)로 잡음을 제거하고, 출력에 **PESQ 성형 필터**를 후처리로 거는 음성 향상 시스템입니다.

- **가중치**: `weights/Predictor.pt`. GAP-URGENet 공개 원본 그대로입니다(sha256 앞자리 `1e58c270c12ab953`).
- **성형 필터 (4차에서 다시 고름)**: 400 Hz 고역통과(6차, 바닥 −25 dB) + 750 Hz 위 −25 dB 선반 + 8개 대역 이득 [+2, 0, +2, 0, 0, 0, 0, +2] dB입니다(`tune/shape2.py`, 값은 `tune/best_params.json`).
  - 과제 **train** 세트(1,296개)로만 골랐고, Validation·unseen은 확인에만 썼습니다. GAP는 과제 데이터로 학습하지 않았으므로 train으로 골라도 공정합니다.
  - 3차의 성형(400 Hz 고역통과, 바닥 −20 dB, 625 Hz 위 −29 dB 선반)은 `--params default`로 그대로 쓸 수 있습니다.
- **모델 코드 수정 (4차)**: `model/tfgridnet.py`의 `torch.istft`에 `length=n_samples`를 넣었습니다.
  - 원래 코드는 길이를 안 줘서 48,000개 중 마지막 128개(48000 % 256)가 항상 0이었습니다.
  - 가중치는 그대로이고, 성형 없는 원본 출력도 Validation 3.412 → 3.534로 오릅니다.
- **이전 제출본**:
  - 1차(하이브리드: 템플릿 매칭 + 신호 처리 + 작은 Conformer)는 커밋 `bd87d2b`에 있습니다.
  - 2차(MP-SENet B_shaped)는 태그 `submission-2`에 있습니다.
  - 3차(GAP Predictor + 1차 성형, istft 수정 전)는 태그 `submission-3`에 있습니다.

| 항목 | 내용 |
|---|---|
| 팀명 | 베이스라인을 이겨보겠습니다! |
| 제출 회차 | 4차 |
| 제출 버전 | 태그 `submission-4` (이 태그가 가리키는 커밋이 제출본입니다) |
| 제출 가중치 | `weights/Predictor.pt` (모델 설정 `cfg`가 같은 파일 안에 들어 있습니다) |

## 실행 방법

**환경**: Python 3.12, Linux에서 확인했습니다. 추론에 필요한 패키지와 버전은 `requirements.txt`에 고정했습니다.

```bash
git clone https://github.com/jh5235/LLM_SAS.git && cd LLM_SAS && git checkout submission-4
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU가 없거나 CUDA 버전이 다르면 torch만 맞는 빌드로 먼저 설치하세요. 예 (CPU):
#   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# 추론: input/의 Noisy WAV마다 output/ 바로 아래에 같은 이름의 WAV를 하나씩 씁니다
python inference.py            # = python inference.py --input input --output output
```

- **입출력**:
  - `input/` 바로 아래의 `.wav`를 모두 처리합니다. 16 kHz 모노가 아니면 오류를 냅니다.
  - 출력은 같은 파일명, 16 kHz 모노, 입력과 같은 샘플 수의 16-bit PCM WAV입니다. 과제 데이터는 48,000개입니다.
- **장치**: GPU가 있으면 GPU를, 없으면 CPU를 씁니다. 파일 하나씩 통째로 처리합니다.
- **외부 의존 없음**: 추론 중에 아무것도 내려받지 않고, 절대 경로도 쓰지 않습니다.
- **가중치 저장 방식**: 가중치(85 MB)는 Git LFS 없이 일반 파일로 들어 있어서, clone만 하면 실제 파일이 받아집니다.
- **성형 없이 실행**: `--no_shape`를 붙이면 모델 출력을 그대로 씁니다(비교용).
- **3차 성형으로 실행**: `--params default`를 붙이면 3차 제출본과 같은 성형 값을 씁니다(비교용).

### 채점 (선택)

```bash
pip install -r requirements-eval.txt   # pesq는 소스 빌드: 파일 안의 주석 참고
python evaluation/eval_pesq.py <clean 폴더> output [파일별.csv]
```

## Validation 결과 (PESQ-WB / SNR, 각 164개)

| 시스템 | Validation PESQ-WB | Validation SNR (dB) | unseen PESQ-WB |
|---|---|---|---|
| 잡음 그대로 | 1.395 | 9.63 | – |
| GAP Predictor 원본 (`--no_shape`) | 3.412 | 20.23 | 3.372 |
| 2차 제출본 MP-SENet B_shaped (`submission-2`) | 3.679 | 2.32 | 3.387 |
| 3차 제출본: GAP Predictor + 1차 성형 (`submission-3`) | 3.777 | 2.35 | 3.746 |
| istft 수정 + 1차 성형 (`--params default`) | 3.829 | – | 3.799 |
| **4차 제출본: istft 수정 + 다시 고른 성형** | **3.893** | **2.33** | **3.846** |

- **Validation**: 과제 Validation 세트입니다. 4차 제출본의 파일별 점수는 `evaluation/results/submission-4_validation.csv`에 있습니다(3차는 `submission-3_validation.csv`).
- **unseen**: 과제 Validation의 clean에 학습에 안 쓴 잡음 7종(babble 포함)을 SNR 0/5/10/15 dB로 섞은 세트입니다. 처음 보는 잡음에서의 성능을 보려고 만들었습니다.
- **측정 방법**:
  - 새로 만든 환경에서 이 저장소의 `inference.py`로 추론하고, `evaluation/eval_pesq.py`로 쟀습니다.
  - SNR = 10·log10(Σclean² / Σ(clean − 출력)²)이고, 파일별 값의 평균입니다.
- **원본보다 나아진 파일 수(3차 성형 기준)**: Validation 146/164개, unseen 158/164개입니다.
- **4차 성형이 3차 성형보다 나은 정도** (둘 다 istft 수정 모델): Validation +0.065 ± 0.010(95% 구간), 143/164개 향상. unseen +0.047 ± 0.010, 131/164개 향상.
- **SNR이 낮은 이유**:
  - 출력이 원래 clean이 아니라 성형한 clean(400–625 Hz 대역만 원래 크기)에 가깝기 때문입니다.
  - 2차 제출본과 같은 이유이고, 순위 기준인 PESQ-WB는 가장 높습니다.
  - SNR을 함께 보려면 `--no_shape` 결과(20.23 dB)와 비교하면 됩니다.

### 필터 구성 비교 (GAP 원본 출력에 후처리, `evaluation/post_eval.json`)

| 후처리 | Validation | unseen |
|---|---|---|
| 없음 | 3.412 | 3.372 |
| 400 Hz 고역통과만 | 3.494 | 3.438 |
| 625 Hz 선반 −29 dB만 | 3.557 | 3.540 |
| 고역통과 + 선반 −15 dB | 3.721 | 3.666 |
| **고역통과 + 선반 −29 dB (채택)** | **3.772** | **3.743** |
| 위 + 게이트 | 3.758 | 3.732 |

- 이 비교는 평가셋 위에서 한 것입니다. 채택한 설정은 2차 제출본의 값을 그대로 썼으므로, 이 표를 보고 고른 것이 아닙니다.
- 이 표는 배치 추론·float 출력으로 쟀습니다. 그래서 위 결과 표(16-bit 저장)와 소수 셋째 자리가 조금 다릅니다.

## 성형 값 다시 고르기 (4차, `tune/`)

```bash
# 1) GAP 원본 출력(성형 전)을 캐시로 저장 (GPU)
python tune/gen_outputs.py --data <train 폴더> --out cache/train.npz
python tune/gen_outputs.py --data <validation 폴더> --out cache/val.npz
# 2) train으로 성형 값 탐색, validation은 확인만 (CPU 여러 코어로 PESQ)
python tune/search.py --train cache/train.npz --check cache/val.npz --key est --out tune_result
```

- **탐색 순서**: (A) 고역통과·바닥·선반 값을 하나씩 바꾸는 좌표 탐색 → (B) 8개 대역 ±2/4/6 dB → (C) train 전체로 기본값·A·A+B 재채점 후 선택 → (D) 확인 세트 결과 출력(여기서는 고르지 않음).
- **train 결과**: 기본 3.688 → A 3.751 → A+B 3.758. 기록은 `evaluation/results/shape_tune/search_est_log.txt`입니다.
- **TTA는 쓰지 않았습니다**: `gen_outputs.py --tta`(앞쪽 0 채움으로 시간 밀기 + 부호 뒤집기 평균)는 istft 수정 모델과 함께 쓰면 끝부분이 튀어 점수가 크게 떨어집니다(밀기 123개 하나만 3.504). 수정 전 모델에서는 +0.03 정도였습니다.

## 미세조정 실험 (모두 원본 + 성형을 넘지 못함)

Predictor를 원본 가중치에서 full fine-tune한 실험 4개입니다. 제출본에는 학습한 가중치를 쓰지 않았습니다.

| 실험 | 바꾼 것 | 결과 |
|---|---|---|
| Exp1 | 데이터: Zeroth-Korean 음성 + 과제 잡음 원본 | 검증 3.22 → 3.16, 12 epoch에서 중단 |
| Exp2 | 손실: MetricGAN 판별기 추가 (가중치 3) | 검증은 올랐지만 Validation −0.038 |
| Exp3 | 데이터: Zeroth + 과제 음성, babble·과제 잡음·MUSAN 혼합 | 원본을 못 넘음 |
| Exp4 | 학습 목표를 성형한 clean으로 | 8 epoch 동안 3.499 → 3.574(평균)로 올랐지만 원본 + 성형(3.757)을 못 넘음 |

- **결과 파일**: 실험별 `log.jsonl`과 `test_summary.json`은 `evaluation/results/`에 있습니다.
- **Exp4의 `test_summary.json` 해석 주의**: diff −0.36은 실제 성능 차이가 아닙니다.
  - `best.pt`가 원본 가중치였는데, 이를 성형 없이 채점한 값과 원본 + 성형을 비교해서 생긴 숫자입니다.
  - 실제로는 학습한 epoch 중 기준을 넘은 것이 없습니다.
- **학습 설정**: RTX 5090 32GB 1장, batch 4, epoch당 2,000 step(약 44분), lr 1e-5(Exp1만 5e-5)입니다.
- **다시 학습할 수 없는 이유**: 학습 스크립트(`training/`)는 06 작업 폴더 구조(`data/external/...`)를 전제로 합니다. 데이터는 아래 이유로 넣지 않았습니다.

## 폴더 구조

```
├── README.md
├── requirements.txt       추론용 (torch, numpy, scipy, soundfile)
├── requirements-eval.txt  채점·학습용 (pesq, torchaudio, soxr)
├── inference.py           ★ 추론: Predictor → 성형(tune/best_params.json) → 클리핑 방지 → 16-bit 저장
├── shaping.py             1–3차 성형 필터 (training/, post_eval.py용)
├── tune/                  ★ 4차 성형: shape2.py(매개변수형 필터), best_params.json(제출 값), 탐색 코드
├── model/                 TF-GridNet, HybridLoss (GAP-URGENet, ESPnet 라이선스 포함)
├── weights/Predictor.pt   ★ 제출 가중치 (설정 포함)
├── training/              미세조정 코드와 실험 스크립트 (Exp1–4)
├── evaluation/
│   ├── eval_pesq.py         채점 (PESQ-WB, SNR)
│   ├── post_eval.py/.json   후처리 변형 비교
│   └── results/             제출본 파일별 점수, 실험별 로그
└── docs/
    └── 구조그림.html          2차 제출본 · GAP · 3차 구조 블록 그림
```

## 넣지 않은 것

- **과제 데이터**: 수강생 음성이라 공개하지 않습니다.
- **잡음 원본**(speechdnn/Noises 미러, MUSAN): 라이선스 표기를 확인하지 못해 넣지 않았습니다.
- **GAP의 나머지 모듈**(DeWavLM, Adapter, Vocoder, PostNet)과 dLLM 갈래: 제출본은 Predictor만 씁니다.

## 출처

- **GAP-URGENet 코드·가중치**: MIT (`model/LICENSE_gap-urgenet`). TF-GridNet은 ESPnet 유래입니다(`model/LICENSE_espnet`).
- **성형 필터**: 1–3차는 이 저장소 2차 제출본(`submission-2`)의 `training/shaping.py`입니다.
