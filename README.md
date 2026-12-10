# 2026 신호 및 시스템 2차 챌린지: 학습셋 잡음 템플릿 + GAP-URGENet Predictor + PESQ 성형

**5차 제출본**은 두 갈래를 결합합니다.

- **템플릿 갈래**: 입력이 과제 **train** 세트의 잡음 템플릿과 일치하면 템플릿을 시간 영역에서 빼고, 작은 Conformer로 이득을 다시 맞춥니다.
- **딥러닝 갈래**: 일치하는 템플릿이 없으면 4차와 같은 딥러닝 경로(GAP-URGENet Predictor + PESQ 성형)로 처리합니다.

템플릿을 추론에 쓰는 방식은 조교님께 허용 여부를 확인받았습니다(12/9 메일 답변). 템플릿은 train 세트의 Noisy−Clean으로만 만들었고, 추론은 Noisy 파일 하나와 제출물의 가중치·템플릿만 읽습니다.

| 시스템 (Validation 164개) | PESQ-WB | SNR (dB) |
|---|---|---|
| 4차: 딥러닝만 (`inference.py`) | 3.893 | 2.33 |
| **5차: 템플릿 결합 (`inference_hybrid.py`)** | **4.319** | **39.79** |

아래 4차 설명(딥러닝 갈래)은 그대로 유효합니다.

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
| 제출 회차 | 5차 |
| 제출 버전 | 태그 `submission-5` (이 태그가 가리키는 커밋이 제출본입니다) |
| 제출 가중치 | `weights/Predictor.pt`(GAP Predictor, 설정 포함), `hybrid/weights/weights.pt`·`config.json`(Conformer) |
| 잡음 템플릿 | `hybrid/bank/noise_bank_train_part0..2.npz` (train 세트로만 생성) |

## 실행 방법

**환경**: Python 3.12, Linux에서 확인했습니다. 추론에 필요한 패키지와 버전은 `requirements.txt`에 고정했습니다.

```bash
git clone https://github.com/jh5235/LLM_SAS.git && cd LLM_SAS && git checkout submission-5
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU가 없거나 CUDA 버전이 다르면 torch만 맞는 빌드로 먼저 설치하세요. 예 (CPU):
#   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# 추론 (5차 제출본): input/의 Noisy WAV마다 output/ 바로 아래에 같은 이름의 WAV를 하나씩 씁니다
python inference_hybrid.py     # = python inference_hybrid.py --input input --output output

# 비교용: 딥러닝만 (4차와 같음)
python inference.py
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

## 템플릿 결합 (5차, `inference_hybrid.py`)

### 템플릿을 만든 데이터와 방법

- **데이터 범위**: 과제 **train** 세트 1,296쌍만 썼습니다. Validation, 히든 테스트, 외부 데이터는 쓰지 않았습니다.
- **개수**: 잡음 종류 88개(Nonspeech 74종, NOISEX-92 14종), 이어 붙인 구간 371개, 총 1,573초입니다.
- **생성 방법** (`hybrid/tools/build_bank.py`, 코드 `hybrid/nr_ref/refnoise.py`의 `stitch`):
  1. 학습쌍마다 잡음 = noisy − clean을 구합니다. 과제 데이터는 noisy = clean + 잡음이 정확히 성립합니다.
  2. 같은 잡음 종류(train 메타데이터의 잡음 코드) 조각끼리 정규화 상호상관이 0.9999 이상이고 0.5초 이상 겹치는 위치를 찾아 이어 붙입니다.
  3. 겹치는 부분은 평균합니다.
  4. int16 + 구간별 배율로 저장하고, 25 MB 미만 세 조각으로 나눴습니다.
- **재생성 명령**: `DATA_ROOT=<과제 데이터 폴더> python hybrid/tools/build_bank.py train bank_train.npz` (조각으로 나누기 전 한 파일로 저장됩니다)
- **템플릿 파일 경로**: `hybrid/bank/noise_bank_train_part0.npz`, `_part1.npz`, `_part2.npz`. `inference_hybrid.py`가 세 조각을 모두 읽습니다.

### 일치 판단 기준 (`hybrid/matcher.py`)

1. **후보 찾기**: 입력과 각 템플릿을 스펙트럼 백색화한 뒤 상호상관으로 정렬 후보를 찾습니다(정규화 상호상관 ≥ 0.10).
2. **상쇄 깊이**: 후보마다 템플릿이 우세한 시간-주파수 빈에서 이득을 다시 맞추고, 잔여 에너지 / 입력 에너지를 잽니다.
3. **채택**: 상쇄 깊이 ≤ 0.17이고 겹친 길이 ≥ 0.25초인 후보만 받아들이고 시간 영역에서 뺍니다. 한 파일에 최대 4개까지 찾습니다.
4. **정확 일치와 근사 일치**: 상쇄 깊이 ≤ 0.13이면 정확 일치, 0.13 초과면 근사 일치로 나눕니다.
5. **이득 보정**: 차감 이득은 작은 Conformer(`hybrid/weights`, train 세트로 학습, 약 700만 파라미터)로 추정한 음성을 이용해 STFT 가중 최소자승으로 다시 맞춥니다(수렴할 때까지, 최대 16회).

### 경로별 처리

| 경로 | 조건 | 처리 |
|---|---|---|
| `dl_only` | 일치하는 템플릿 없음 (**처음 보는 잡음 포함**) | 딥러닝만: GAP Predictor + 성형 (4차 `inference.py`와 같은 출력) |
| `nonspeech_exact` | Nonspeech 템플릿, 정확 일치, 파일 전체 | 템플릿 차감 결과 |
| `nonspeech_partial` | Nonspeech, 정확 일치, 일부 구간만 | 덮인 구간 = 차감 결과, 나머지 = 신호 처리(Log-MMSE, 템플릿 잡음을 사전 정보로 사용) |
| `nonspeech_approx` | Nonspeech, 근사 일치 | 차감 결과에 신호 처리 추가 |
| `noisex_exact` | NOISEX-92, 정확 일치, 파일 전체 | 차감 결과 + 1차 성형(고역통과 + 선반 + 게이트) |
| `noisex_partial` | NOISEX-92, 정확 일치, 일부 구간만 | 덮인 구간 = 차감 결과 + 1차 성형, 나머지 = GAP + 성형 |
| `noisex_approx->dl` | NOISEX-92, 근사 일치 | 템플릿을 믿지 않고 딥러닝만 |

- **처음 보는 잡음**: 일치하는 템플릿이 없으므로 `dl_only`로 처리됩니다.
  - 확인 1: Validation clean에 학습에 쓰지 않은 화자 6명의 babble을 섞은 세트 164개에서 템플릿 일치는 0개였습니다.
  - 확인 2: Validation에서 일치 없음으로 판정된 25개 파일의 출력은 `inference.py`와 같습니다(평균 PESQ 3.872로 동일).
- **파일별 기록**: `--routes routes.csv`를 주면 파일별 경로, 일치한 잡음 코드, 상쇄 깊이, 덮인 비율, 이득을 CSV로 남깁니다.

### Validation 결과: 딥러닝만 vs 템플릿 결합 (164개)

| 경로 | 파일 수 | 딥러닝만 PESQ-WB | 결합 PESQ-WB | 딥러닝만 SNR | 결합 SNR | 좋아짐 / 나빠짐 |
|---|---|---|---|---|---|---|
| `dl_only` | 25 | 3.872 | 3.872 | 2.38 | 2.38 | 같은 출력 |
| `noisex_approx->dl` | 3 | 3.780 | 3.780 | 2.06 | 2.06 | 같은 출력 |
| `nonspeech_exact` | 97 | 3.991 | **4.596** | 2.39 | 62.46 | 94 / 3 |
| `nonspeech_partial` | 9 | 3.995 | 4.175 | 2.07 | 29.95 | 5 / 4 |
| `nonspeech_approx` | 2 | 4.038 | 4.299 | 1.94 | 34.71 | 1 / 1 |
| `noisex_exact` | 10 | 3.674 | 3.965 | 2.65 | 2.68 | 7 / 3 |
| `noisex_partial` | 18 | 3.469 | 3.807 | 1.95 | 2.01 | 14 / 4 |
| **전체** | **164** | **3.893** | **4.319** | **2.33** | **39.79** | **131 / 29** |

- **템플릿이 실제로 적용된 파일**: 136개(경로 `dl_only`, `noisex_approx->dl` 제외)입니다.
- **전체 차이**: +0.426 ± 0.072(95% 구간)입니다.
- **파일별 점수**: `evaluation/results/submission-5_validation.csv`에 경로, 잡음 코드, 상쇄 깊이, 두 방식의 PESQ-WB·SNR이 있습니다.
- **크게 좋아진 사례**: Nonspeech 잡음이 정확히 일치한 파일입니다. 잡음이 거의 완전히 빠져 SNR이 60 dB대가 됩니다.
  - 예: `speaker040_utt01_seg0006`(N045) 2.64 → 4.64, `speaker007_utt01_seg0006`(N073) 2.88 → 4.64
- **나빠진 사례**:
  - 같은 파일에 두 잡음이 겹친 경우: `speaker037_utt02_seg0002`(N088 + N095) 4.23 → 3.65
  - NOISEX 군용 소음이 겹친 경우: `speaker016_utt02_seg0004`(m109 + machinegun) 3.65 → 3.15
  - NOISEX 엔진음: `speaker007_utt01_seg0009`(destroyerengine, 상쇄 깊이 0.105로 경계 근처) 3.50 → 3.06
  - NOISEX 잡음은 긴 녹음의 다른 구간이라 train 템플릿이 덮지 못하는 부분이 남고, 잔여 잡음이 있는 출력에서는 딥러닝이 더 나은 경우가 있습니다.
- **경로 선택에 대한 주의**:
  - NOISEX 근사 일치(3개)와 NOISEX 일부 일치의 나머지 구간(18개)을 딥러닝으로 보내는 규칙은 Validation 점수를 보고 정했습니다. 해당 파일이 적어 Validation 수치가 조금 후할 수 있습니다.
  - 나머지 경로는 1차 하이브리드(커밋 `bd87d2b`)의 규칙 그대로입니다.
- **실행 시간**: 노트북 CPU(i7-1260P)에서 164개에 약 75분이 걸렸습니다.
  - 템플릿 매칭 약 10분(4프로세스)이고, 나머지는 Conformer 이득 반복과 GAP 추론입니다.
  - GPU가 있으면 GAP 추론은 GPU로 돌아갑니다. `--jobs`로 매칭 프로세스 수를 늘릴 수 있습니다.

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
├── inference_hybrid.py    ★ 5차 추론: 템플릿 매칭 → 경로별 처리(템플릿 차감 / GAP + 성형) → 16-bit 저장
├── inference.py           딥러닝만 (4차): Predictor → 성형(tune/best_params.json) → 클리핑 방지 → 16-bit 저장
├── hybrid/                ★ 템플릿 갈래
│   ├── bank/                train 세트로 만든 잡음 템플릿 (3조각)
│   ├── weights/             이득 보정용 Conformer (weights.pt, config.json)
│   ├── matcher.py, nr_ref/  템플릿 매칭·차감, 신호 처리 (1차 하이브리드 코드)
│   ├── models.py            Conformer 정의
│   ├── tools/build_bank.py  템플릿 생성 코드
│   └── training_conformer/  Conformer 학습 코드 (1차 하이브리드와 같음)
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
- **템플릿 갈래 코드·Conformer**: 이 저장소 1차 제출본(커밋 `bd87d2b`)의 하이브리드 코드입니다.
- **성형 필터**: 1–3차는 이 저장소 2차 제출본(`submission-2`)의 `training/shaping.py`입니다.
