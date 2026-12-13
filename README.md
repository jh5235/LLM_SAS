# 2026 신호 및 시스템 2차 챌린지: 학습셋 잡음 템플릿 + GAP-URGENet Predictor + PESQ 성형 + PESQ 손실 후처리망 4개 평균

**7차(최종) 제출본**은 6차와 같은 구조에서 PESQ 후처리망을 **4개로 늘려 출력을 평균**합니다(아래 "7차" 절). 나머지는 6차와 같고, 구조 그림은 `docs/fig_model.png`에 있습니다.

- **템플릿 갈래 (5차와 같음)**: Nonspeech 잡음 템플릿과 **정확히** 일치하는 파일만 템플릿 차감 결과를 그대로 씁니다.
- **딥러닝 갈래 (6차에서 바꿈)**: 나머지 파일은 모두 이 갈래로 처리합니다. 처음 보는 잡음은 일치하는 템플릿이 없으므로 항상 이 갈래입니다.
  1. **입력**: 일치 없음이면 Noisy 그대로, 일부·근사 일치와 NOISEX 일치이면 템플릿을 뺀 신호를 넣습니다.
  2. **GAP Predictor + flip TTA**: f(x)와 −f(−x)의 평균을 씁니다.
  3. **PESQ 성형**: 4차와 같습니다.
  4. **PESQ 손실 후처리망 4개 평균 (7차)**: 각각 시간-주파수 칸별 이득을 곱해 세부를 조정하고(양방향 GRU), 네 출력을 평균합니다. 가중치는 `weights/pesqpf/`에 있습니다. 그중 하나는 GAP의 DeWavLM 특징을 함께 씁니다(`weights/dewavlm/`).

템플릿을 추론에 쓰는 방식은 조교님께 허용 여부를 확인받았습니다(12/9 메일 답변). 템플릿은 train 세트의 Noisy−Clean으로만 만들었고, 추론은 Noisy 파일 하나와 제출물의 가중치·템플릿만 읽습니다.

| 시스템 | Validation PESQ-WB | Validation SNR (dB) | unseen PESQ-WB | unknown PESQ-WB |
|---|---|---|---|---|
| 4차: 딥러닝만 (`inference_dl.py`) | 3.893 | 2.33 | 3.846 | 3.925 |
| 5차: 템플릿 결합 (`inference_hybrid.py`) | 4.319 | 39.79 | 3.845 | 3.924 |
| 6차 경로 + flip TTA, 후처리망 없음 (`inference.py --no_pf`) | 4.391 | 37.85 | 3.851 | 3.927 |
| 6차: 위 + PESQ 후처리망 1개 (`submission-6`) | 4.411 | 37.66 | 3.924 | 3.997 |
| **7차(최종): 위 + PESQ 후처리망 4개 평균 (`inference.py`)** | **4.423** | **37.67** | **3.953** | **4.017** |

- **unseen**과 **unknown**은 처음 보는 잡음에서의 성능을 보려고 직접 만든 세트입니다.
  - 공통: 과제 Validation clean에 학습에 쓰지 않은 잡음을 SNR 0/5/10/15 dB로 섞었습니다.
  - unseen(164개): babble과 Nonspeech 6종입니다.
  - unknown(656개): ESC-50 환경음 5개 범주입니다.
  - 이 세트들에서는 템플릿 일치가 0개라 모두 딥러닝 갈래로 처리됩니다.
- **fresh1**(400개): 7차 후보를 고른 뒤 확인용으로 만든 세트입니다. Zeroth-Korean test 화자 10명과 학습에 쓰지 않은 DNS·WHAM! 잡음으로 만들었습니다. 6차 3.918 → 7차 3.941입니다.
- **최종본 선택 근거**: 후처리망은 학습 세트에서 잡음 종류 20%를 통째로 뺀 "고르기 세트"의 공식 PESQ-WB로 골랐습니다. Validation·unseen·unknown은 마지막 확인에만 썼습니다.
  - 후처리망을 붙이기 전(6차 경로 + flip) 대비: unseen +0.073 ± 0.023(95% 구간, 164개 중 137개 향상), unknown +0.071 ± 0.008(656개 중 530개 향상), Validation +0.020 ± 0.012입니다.
- **SNR이 낮은 이유**: 딥러닝 갈래는 PESQ-WB를 위해 400–750 Hz 밖을 크게 줄입니다(성형). 그래서 SNR은 2 dB 안팎입니다. Validation 평균 SNR이 높은 것은 템플릿 차감 파일(60 dB대) 때문입니다.

| 항목 | 내용 |
|---|---|
| 팀명 | 베이스라인을 이겨보겠습니다! |
| 제출 회차 | 7차(최종) |
| 제출 버전 | 태그 `submission-7` (이 태그가 가리키는 커밋이 제출본입니다) |
| 제출 가중치 | `weights/Predictor.pt`(GAP Predictor, 설정 포함), `weights/pesqpf/*.pt`(PESQ 후처리망 4개), `weights/dewavlm/DeWavLM-Omni.fp16.pt.part00..06`(DeWavLM, fp16, 조각), `hybrid/weights/weights.pt`·`config.json`(Conformer) |
| 설정 파일 | `max_config.json`(경로별 처리, TTA, 후처리망 4개·DeWavLM 경로), `tune/best_params.json`(성형 값) |
| 잡음 템플릿 | `hybrid/bank/noise_bank_train_part0..2.npz` (train 세트로만 생성) |

## 실행 방법

**환경**: Python 3.12, Linux에서 확인했습니다. 추론에 필요한 패키지와 버전은 `requirements.txt`에 고정했습니다(5차와 같고, 새로 추가한 패키지는 없습니다).

```bash
git clone https://github.com/jh5235/LLM_SAS.git && cd LLM_SAS && git checkout submission-7
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU가 없거나 CUDA 버전이 다르면 torch만 맞는 빌드로 먼저 설치하세요. 예 (CPU):
#   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# 추론 (7차 최종 제출본): input/의 Noisy WAV마다 output/ 바로 아래에 같은 이름의 WAV를 하나씩 씁니다
python inference.py            # = python inference.py --input input --output output

# 선택 옵션
python inference.py --routes routes.csv   # 파일별 경로·레시피 기록 (output/ 밖에 저장)
python inference.py --jobs 8              # 템플릿 매칭 프로세스 수 (기본: CPU 수, 최대 8)

# 비교용
python inference.py --no_pf    # 후처리망 끔 (6차 경로 + flip TTA)
git checkout submission-6 && python inference.py   # 6차 제출본 (후처리망 1개)
python inference_hybrid.py     # 5차 제출본
python inference_dl.py         # 4차 제출본 (딥러닝만)
```

- **입출력**:
  - `input/` 바로 아래의 `.wav`를 모두 처리합니다. 16 kHz 모노가 아니면 오류를 냅니다.
  - 출력은 같은 파일명, 16 kHz 모노, 입력과 같은 샘플 수의 16-bit PCM WAV입니다. 과제 데이터는 48,000개입니다.
  - `output/`에는 WAV 외에 다른 파일을 쓰지 않습니다.
- **장치**: GPU가 있으면 GPU를, 없으면 CPU를 씁니다. 파일마다 따로 처리합니다. GPU에서는 계산만 여러 파일을 묶고, 파일끼리 정보를 공유하지 않습니다.
- **실행 시간**: RTX 5090 + CPU 8프로세스에서 Validation 164개에 약 1분 45초가 걸렸습니다. CPU만으로도 실행됩니다(파일 2개로 확인, GPU 출력과 최대 차이 0.0002). GPU가 없으면 GAP 추론이 파일당 수십 초라 훨씬 오래 걸립니다.
- **외부 의존 없음**: 추론 중에 아무것도 내려받지 않고, 절대 경로도 쓰지 않습니다.
- **가중치 저장 방식**: Git LFS 없이 일반 파일로 들어 있어서, clone만 하면 실제 파일이 받아집니다.
  - GAP Predictor 85 MB, 후처리망 4개 62 MB
  - DeWavLM 631 MB: GitHub 파일당 100 MB 제한 때문에 fp16으로 줄여 90 MB 조각 7개로 나눴고, 추론 때 이어 붙여 읽습니다(`max/dewavlm/extractor.py`). 저장소 전체는 약 0.8 GB이고, clone에 몇 분 걸릴 수 있습니다.
- **4차 단독 옵션**: `inference_dl.py`에는 `--no_shape`(성형 끔), `--params default`(3차 성형 값)가 있습니다.

### 채점 (선택)

```bash
pip install -r requirements-eval.txt   # pesq는 소스 빌드: 파일 안의 주석 참고
python evaluation/eval_pesq.py <clean 폴더> output [파일별.csv]
```

## 딥러닝 갈래 결과, 4차까지 (PESQ-WB / SNR, 각 164개)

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

## 7차: PESQ 후처리망 4개 평균 (`max/pesqpf.py`, `weights/pesqpf/`)

6차 제출 뒤, 같은 선택 규칙으로 후처리망을 더 학습해 비교했습니다. 이미 학습한 모델은 버리지 않고 이어서 학습했습니다(`train_pf2.py --init`).

### 가설과 비교 (6차 후처리망 대비 차이; 고르기 세트로 고르고 unseen·unknown으로 확인)

| 후보 | 고르기 세트 | unseen | unknown |
|---|---|---|---|
| seed만 바꾼 모델 (`e_s1`) | +0.002 | −0.013 | −0.019 |
| 은닉 512 (`e_h512`) | +0.005 | −0.005 | −0.006 |
| + GAP DeWavLM 특징 (`e_dew`) | −0.001 | −0.033 | −0.020 |
| 위 4개 출력 평균 | +0.026 | +0.028 | +0.020 |
| 4개를 babble 보강 데이터로 이어 학습한 뒤 평균 (**제출**) | **+0.030** | **+0.028** | **+0.017** |
| DeWavLM 모델을 뺀 3개 평균 | +0.024 | +0.022 | +0.013 |

- **모델 하나는 6차를 넘지 못했습니다.** seed만 바꿔도 unseen 차이가 0.01 넘게 벌어져, 0.01 수준의 단일 모델 차이는 우연일 수 있습니다.
- **평균은 세 세트 모두에서 올랐습니다.** 서로 다르게 학습한 모델의 오차가 상쇄되는 것으로 봅니다. DeWavLM 모델은 단독으로는 가장 낮았지만, 평균에 넣으면 꾸준히 도움이 됐습니다.
- **babble 보강**:
  - 데이터: Zeroth 학습 화자 3~6명의 발화를 겹쳐 3,000개를 만들었습니다(`pesqpost/build_babble.py`). 평가용 babble과 화자가 겹치지 않습니다.
  - 결과: 이어 학습해도 unseen의 babble 24개 점수는 모델 하나로는 거의 같았습니다(3.615 → 3.611).
  - babble 점수를 올린 것은 평균이었습니다(4개 평균 3.642).
- **고르기 세트는 고정했습니다**: babble 세트를 학습에 더한 뒤에도 기존 세트의 고르기 분할을 그대로 유지했습니다(`--hold_sets`). 그래서 모든 후보를 같은 세트로 비교했습니다.
- **fresh1 확인**: 6차 3.918 → 7차 3.941(+0.023 ± 0.004, 305개 향상 / 94개 하락). 다만 이 세트는 후보를 비교하면서 세 번 봤습니다.

### 7차 구성

| 가중치 | 출발 모델 | 은닉 | 입력 |
|---|---|---|---|
| `e_b.pt` | 6차 제출 후처리망 | 256 | B, X |
| `e_b_h512.pt` | 은닉 512 모델 | 512 | B, X |
| `e_b_s1.pt` | seed 1 모델 | 256 | B, X |
| `e_b_dew.pt` | DeWavLM 특징 모델 | 256 | B, X, DeWavLM(X) 층 4·8·12·16·20·24 가중합 |

- **이어 학습 설정**: 각 모델을 과제 train + remix + 확장 혼합 + babble 3,000개로 lr 1e-4, 최대 12 epoch 동안 이어서 학습했습니다. 고르기 세트 점수가 가장 높은 epoch를 썼습니다.
- **DeWavLM-Omni**: GAP-URGENet 공개 가중치(WavLM-Large 구조)입니다. 고정해 두고 특징만 뽑습니다. 제출본은 fp16으로 저장했고, 원본 fp32와 출력이 같은 점수(4.4232)임을 확인했습니다.

### Validation 결과: 6차 vs 7차

- 전체: 4.411 → 4.423(+0.013 ± 0.005, 55개 향상 / 11개 하락), SNR 37.66 → 37.67 dB
- 파일별 값: `evaluation/results/submission-7_validation.csv`. 새로 clone한 저장소에서 `inference.py`로 처리한 결과입니다.

## 6차: 경로 정리 + flip TTA + PESQ 손실 후처리망 (`inference.py` = `inference_max.py`)

### 5차에서 바꾼 것과 이유

| 바꾼 것 | 이유 | Validation | unseen |
|---|---|---|---|
| 템플릿 경로 중 Nonspeech 정확 일치만 템플릿 차감, 나머지 일치 경로는 템플릿을 뺀 신호에 GAP + 성형 (`gap_yg`) | 5차에서 신호 처리(Log-MMSE, 1차 성형)를 쓰던 경로가 GAP보다 낮았음 | 4.319 → 4.391 | 변화 없음 (일치 0개) |
| flip TTA: ½·[f(x) − f(−x)] | 앙상블 후보 8종을 train에서 고르면 GAP 단독을 넘는 조합이 없었고, flip만 통과 | +0.000 | +0.005 |
| PESQ 손실 후처리망 (`dl`, `gap_yg` 경로) | 처음 보는 잡음에서 딥러닝 갈래 자체를 올리기 위함 | 4.391 → 4.411 | 3.851 → 3.924 |

- **경로별 처리 (`max_config.json`의 `routes`)**:
  - `nonspeech_exact`: `cur`, 5차와 같은 템플릿 차감 출력입니다.
  - `dl_only`: `dl`, GAP + 성형 + 후처리망입니다.
  - 나머지(`nonspeech_partial`, `nonspeech_approx`, `noisex_*`): `gap_yg`, 템플릿을 뺀 신호에 GAP + 성형 + 후처리망입니다.
- **Validation 경로별 파일 수**: `cur` 97, `dl+pf` 25, `gap_yg+pf` 42입니다(`--routes`로 확인).

### PESQ 손실 후처리망 (6차: 1개, 가중치 `weights/pesq_postfilter.pt`는 태그 `submission-6`에 있음)

- **입력**: B = 딥러닝 갈래 출력(GAP + 성형, 16-bit로 저장되는 값과 같음)과 X = Noisy입니다. 둘 다 STFT(512, hop 128, Hann)를 거쳐 log(1 + 10|S|) 특징 257 × 2가 됩니다.
- **구조**: Linear(514 → 256) + LayerNorm + GELU → 양방향 GRU 2층(은닉 256) → Linear(512 → 257) → g = 2·sigmoid(·) 순서입니다. 파라미터는 2,236,417개입니다.
- **출력**: Y = iSTFT(g · STFT(B)), 위상은 B 그대로입니다.
  - g는 0~2배입니다. 마지막 층을 0으로 초기화해 학습 전에는 g = 1(B 그대로)입니다.
- **손실**: L = torch-pesq(clean, Y) + 0.3 · mean|log|Y| − log|B||입니다.
  - 앞 항은 미분 가능한 PESQ입니다.
  - 뒤 항은 B에서 너무 멀어지지 않게 하는 항으로, PESQ만 올리는 왜곡을 막습니다.
- **학습 데이터**(코드 `pesqpost/`):
  - 과제 train 1,296개
  - train 음성과 잡음을 다시 섞은 1,296개
  - 확장 혼합 8,000개(`pesqpost/build_ext.py`)
    - 음성: Zeroth-Korean 70% + 과제 train 30%
    - 잡음: MUSAN, DEMAND, WHAM!, DNS Challenge noise, CHiME-3 배경 잡음, 과제 train 잡음
    - 섞는 방법: 과제와 같은 규칙(SNR 0/5/10/15 dB, 피크 정규화)
- **평가 세트 오염 방지**: ESC-50과 그 원천인 FSD50K, unseen 세트의 잡음은 학습에 넣지 않았습니다.
- **학습 설정**: GAP와 성형은 고정하고 후처리망만 학습했습니다.
  - AdamW(lr 3e-4, weight decay 1e-4), 배치 16, 기울기 노름 5로 자르기
  - 최대 40 epoch, 6 epoch 동안 오르지 않으면 중단
  - RTX 5090 1장, epoch당 약 1분
- **가중치 선택 근거**: 학습 세트에서 잡음 종류(파일) 20%를 통째로 빼 "고르기 세트"(2,526개)를 만들었습니다(seed 123).
  - 이 세트의 공식 PESQ-WB가 가장 높은 epoch(18)를 골랐습니다.
  - 여러 설정 중 최종본도 같은 기준으로 고른 뒤 unseen·unknown으로 확인했습니다.

### 후처리망 비교 실험 (4차 딥러닝 출력 대비 차이, 95% 구간)

| 설정 | Validation | unseen | unknown | unseen SNR |
|---|---|---|---|---|
| 과제 데이터, λ 0.1 | +0.098 ± 0.015 | +0.064 ± 0.023 | +0.068 ± 0.010 | 1.67 |
| 과제 데이터, λ 0.3 | +0.089 ± 0.015 | +0.065 ± 0.014 | +0.065 ± 0.008 | 1.90 |
| + GAP 생성형 가지(WavLM → Vocos, LM 후보정) 입력 | +0.084 ± 0.023 | +0.055 ± 0.024 | +0.047 ± 0.013 | 1.47 |
| + 공개 모델 3개 출력 칸별 융합 | +0.113 ± 0.022 | **−0.055 ± 0.062** | +0.058 ± 0.015 | 1.47 |
| + WavLM-Base+ 특징 | +0.079 ± 0.018 | +0.049 ± 0.016 | +0.049 ± 0.011 | 1.49 |
| 은닉 512 | +0.103 ± 0.016 | +0.069 ± 0.023 | +0.064 ± 0.012 | 1.60 |
| **확장 데이터, λ 0.3 (제출)** | **+0.102 ± 0.017** | **+0.075 ± 0.023** | **+0.077 ± 0.008** | **1.89** |
| 확장 데이터, λ 1.0 | +0.078 ± 0.013 | +0.045 ± 0.022 | +0.057 ± 0.008 | 2.06 |

- **LM(생성형) 후보정**: 생성형 출력만 쓰면 3.02, 섞어도 3.81로 4차(3.893)보다 낮았습니다. 생성 음성은 원본과 파형이 정렬되지 않아 PESQ에 불리하므로 빼었습니다.
- **공개 모델 융합**: Validation에서는 가장 높았지만 unseen에서 떨어져 과적합으로 판단했습니다.
- **알려진 약점**: Validation의 `noisex_exact` 10개에서는 후처리망이 −0.06이었습니다. 템플릿을 뺀 신호는 학습 때 보지 못한 입력 형태입니다. 10개뿐이라 규칙을 바꾸지 않았습니다.

### Validation 결과: 5차 vs 6차 (경로별, 164개)

`evaluation/results/submission-6_validation.csv`에 파일별 경로, 레시피, PESQ-WB·SNR이 있습니다. 새로 clone한 저장소에서 `inference.py`로 처리한 결과입니다.

| 경로 | 6차 레시피 | 파일 수 | 5차 PESQ-WB | 6차 PESQ-WB | 5차 SNR | 6차 SNR | 좋아짐 / 나빠짐 |
|---|---|---|---|---|---|---|---|
| `dl_only` | dl+pf | 25 | 3.872 | 3.989 | 2.38 | 1.88 | 22 / 3 |
| `nonspeech_exact` | cur | 97 | 4.596 | 4.596 | 62.46 | 62.46 | 2 / 2 |
| `nonspeech_partial` | gap_yg+pf | 9 | 4.175 | 4.367 | 29.95 | 1.70 | 7 / 2 |
| `nonspeech_approx` | gap_yg+pf | 2 | 4.299 | 4.382 | 34.71 | 1.14 | 1 / 1 |
| `noisex_exact` | gap_yg+pf | 10 | 3.965 | 4.247 | 2.68 | 2.27 | 8 / 2 |
| `noisex_partial` | gap_yg+pf | 18 | 3.807 | 4.150 | 2.01 | 1.56 | 18 / 0 |
| `noisex_approx` | gap_yg+pf | 3 | 3.780 | 4.181 | 2.05 | 1.12 | 3 / 0 |
| **전체** | | **164** | **4.319** | **4.411** | **39.79** | **37.66** | **61 / 10** |

- 전체 차이: +0.092 ± 0.029(95% 구간)입니다.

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
├── inference.py           ★ 6차(최종) 추론 진입점 (inference_max.py를 실행)
├── inference_max.py       ★ 템플릿 매칭 → 경로별 처리 → GAP(flip TTA) + 성형 → PESQ 후처리망 → 16-bit 저장
├── max_config.json        ★ 경로별 레시피, TTA, 후처리망 경로
├── max/                   ★ 6·7차 코드: core.py(성분·레시피), engine.py(GAP·Conformer 실행), pesqpf.py(후처리망 평균), selftmpl.py
│   └── dewavlm/             DeWavLM 특징 추출 (WavLM 코드, 라이선스 포함)
├── inference_hybrid.py    5차 추론: 템플릿 매칭 → 경로별 처리(템플릿 차감 / GAP + 성형) → 16-bit 저장
├── inference_dl.py        딥러닝만 (4차): Predictor → 성형(tune/best_params.json) → 클리핑 방지 → 16-bit 저장
├── pesqpost/              후처리망 학습·평가 코드 (train_pf2.py, sel_eval.py, build_ext.py, build_babble.py, build_fresh.py 등, 작업 폴더 구조 전제)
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
├── weights/
│   ├── Predictor.pt         ★ GAP Predictor 가중치 (설정 포함)
│   ├── pesqpf/              ★ PESQ 후처리망 4개 (7차)
│   └── dewavlm/             ★ DeWavLM-Omni fp16 조각 7개
├── training/              미세조정 코드와 실험 스크립트 (Exp1–4)
├── evaluation/
│   ├── eval_pesq.py         채점 (PESQ-WB, SNR)
│   ├── post_eval.py/.json   후처리 변형 비교
│   └── results/             제출본 파일별 점수, 실험별 로그
└── docs/
    ├── 구조그림.html          2차 제출본 · GAP · 3차 구조 블록 그림
    ├── fig_model.png        6차 최종 모델 구조
    └── fig_pipeline.png     6차 처리 흐름
```

## 넣지 않은 것

- **과제 데이터**: 수강생 음성이라 공개하지 않습니다.
- **잡음 원본**(speechdnn/Noises 미러, MUSAN): 라이선스 표기를 확인하지 못해 넣지 않았습니다.
- **GAP의 나머지 모듈**(DeWavLM, Adapter, Vocoder, PostNet)과 dLLM 갈래: 제출본은 Predictor만 씁니다. 생성형 가지는 후처리 비교 실험에만 썼습니다.
- **확장 혼합 데이터와 공개 잡음 원본**: 용량과 재배포 조건 때문에 넣지 않았습니다. 만드는 코드는 `pesqpost/build_ext.py`입니다.
- **비교 실험에만 쓴 공개 모델 가중치**(MP-SENet, MossFormerGAN, TF-Locoformer 등): 제출본에서 쓰지 않습니다.

## 출처

- **GAP-URGENet 코드·가중치**: MIT (`model/LICENSE_gap-urgenet`). TF-GridNet은 ESPnet 유래입니다(`model/LICENSE_espnet`).
- **템플릿 갈래 코드·Conformer**: 이 저장소 1차 제출본(커밋 `bd87d2b`)의 하이브리드 코드입니다.
- **성형 필터**: 1–3차는 이 저장소 2차 제출본(`submission-2`)의 `training/shaping.py`입니다.
- **PESQ 후처리망**: 이 저장소에서 새로 학습했습니다. 손실은 torch-pesq(github.com/audiolabs/torch-pesq, 학습에만 사용, 추론에는 필요 없음)입니다.
- **후처리망 학습 데이터**:
  - Zeroth-Korean(OpenSLR 40)
  - MUSAN(OpenSLR 17)
  - DEMAND, WHAM!: Hugging Face `philgzl/demand`, `philgzl/wham`
  - DNS Challenge noise: Hugging Face `humanify/DNS-Noise`, 일부 샤드
  - CHiME-3 배경 잡음: Hugging Face `chimechallenge/chime3-background-noise`, CH1
- **unknown 평가 세트 잡음**: ESC-50(github.com/karolpiczak/ESC-50), 평가에만 사용했습니다.
- **DeWavLM-Omni 가중치·코드**: GAP-URGENet 공개 저장소(MIT)입니다. WavLM 코드는 Microsoft(MIT, `max/dewavlm/LICENSE_wavlm`)이고, 특징 추출기는 Cisco 코드(Apache-2.0, `max/dewavlm/LICENSE_pase`)를 고쳐 썼습니다.
- **babble 보강·fresh1 세트**: Zeroth-Korean train(babble 재료), test(fresh1 음성)입니다.
