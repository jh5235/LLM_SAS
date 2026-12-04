# 2026 신호 및 시스템 2차 챌린지: 히든 새 잡음 대응 MP-SENet

히든 테스트에 새로 들어간 **사람 소리 잡음**(군중, babble, 기침, 웃음, 코골이, 하품, 울음)에 대비한 음성 잡음 제거 모델입니다.
DNS로 사전학습된 [MP-SENet](https://github.com/yxlu-0102/MP-SENet)을 사람 소리 잡음이 섞인 데이터로 **풀튜닝**했습니다.

- **제출 가중치**: `weights/B_shaped/g_best`. PESQ 성형 목표를 쓴 풀튜닝 모델입니다.
- 1차 제출본(하이브리드: 템플릿 매칭 + 신호 처리 + 작은 Conformer)은 커밋 `bd87d2b`에 있습니다.

| 항목 | 내용 |
|---|---|
| 팀명 | 베이스라인을 이겨보겠습니다! |
| 제출 회차 | 2차 |
| 제출 버전 | 태그 `submission-2` (이 태그가 가리키는 커밋이 제출본입니다) |
| 제출 가중치 | `weights/B_shaped/g_best` (+ 같은 폴더의 `config.json`) |

## 결과 (PESQ-WB / SNR, 각 164개)

| 시스템 | 실제 Validation PESQ-WB | 실제 Validation SNR (dB) | 가짜 새 잡음 PESQ-WB | 가짜 새 잡음 SNR (dB) | PESQ 평균 |
|---|---|---|---|---|---|
| 잡음 그대로 | 1.395 | 9.63 | 1.337 | – | 1.366 |
| MP-SENet DNS 가중치 그대로 | 3.176 | 18.23 | 2.293 | – | 2.734 |
| 1차 제출본 (하이브리드) | 4.226 | – | 2.344 | – | 3.285 |
| clean 목표 풀튜닝 (`weights/A_clean`) | 3.304 | 19.74 | 2.720 | 15.96 | 3.012 |
| **PESQ 성형 목표 풀튜닝 (`weights/B_shaped`)** | **3.679** | **2.32** | **3.262** | **2.25** | **3.470** |
| 성형 목표 + LoRA r16 / r64 (비교용, 가중치 미포함) | 3.637 / 3.657 | 2.30 / 2.29 | 3.205 / 3.191 | 2.23 / 2.23 | 3.421 / 3.424 |

- SNR = 10·log10(Σclean² / Σ(clean − 출력)²), 파일별 값의 평균입니다(`evaluation/eval_pesq.py`).
- 잡음 그대로·DNS 가중치의 실제 Validation SNR은 2026-12-04에 다시 측정했습니다. 가짜 새 잡음 세트는 지금 남아 있지 않아 SNR을 다시 잴 수 없었고(–), 1차 제출본은 당시 SNR을 기록하지 않았습니다.
- **제출 모델 SNR이 낮은 이유**: B_shaped는 clean이 아니라 PESQ에 맞춰 성형한 clean(400 Hz 고역통과, 625 Hz 위 −29 dB 선반)을 목표로 학습했습니다. 출력이 원래 clean과 파형·스펙트럼 크기가 달라서 SNR은 낮지만, 순위 기준인 PESQ-WB는 가장 높습니다. SNR을 함께 보려면 clean 목표 모델(`A_clean`, 19.74 dB)과 비교하면 됩니다.
- **제출 가중치 선택 근거**: 실제 Validation과 가짜 새 잡음 PESQ-WB 평균이 가장 높은 모델입니다(3.470). 히든 테스트에 새 잡음이 들어가므로, 실제 Validation 점수가 더 높은 1차 제출본(4.226) 대신 새 잡음에서 크게 앞서는 이 모델을 골랐습니다.

- **가짜 새 잡음**: Validation 음성에 babble을 섞은 세트입니다. babble은 학습에 쓰지 않은 Train 화자 10명으로 만들었습니다(`training/make_pseudo_babble.py`).
- **제출 모델의 그룹별 점수**: 실제 Validation에서 NOISEX-92 3.455, Nonspeech 3.782입니다.
- **LoRA**: 풀튜닝보다 유의하게 낮았습니다.
  - 같은 파일끼리 짝지은 차이가 −0.02~−0.07이고, 95% 구간이 0을 넘지 않습니다.
  - MP-SENet에서 LoRA가 붙는 층은 파라미터의 약 12%뿐입니다. GRU(53%)와 일반 Conv(35%)는 얼린 채 남습니다.
- **주의할 점**:
  - 가짜 새 잡음의 babble은 학습용 합성 babble과 같은 코퍼스(다른 화자)라서 점수가 낙관적일 수 있습니다.
  - 성형 목표 모델의 출력 SNR은 약 2.3 dB입니다. 보조 지표 표에 함께 적어야 합니다.
- **파일별 점수**: `evaluation/results/<모델>/{val,pseudo_babble}.csv`
- **재현 확인**: 이 저장소를 새로 clone해서 돌리면 출력 WAV가 학습 때 출력과 바이트까지 같습니다(2026-12-01).

## 폴더 구조

```
├── README.md
├── requirements.txt
├── inference.py               ★ 추론 진입점: 입력 폴더 → 출력 폴더
├── model/                     모델 코드 (공식 MP-SENet)
│   ├── models/                  MPNet 생성기, Transformer 블록, PESQ 판별기
│   ├── dataset.py               STFT(크기·위상 압축), 학습 데이터 로딩
│   ├── env.py, utils.py
├── weights/                   가중치 (각 폴더에 config.json, run_args.json)
│   ├── B_shaped/g_best          ★ 제출 모델: PESQ 성형 목표 풀튜닝, 40,000 step
│   ├── A_clean/g_best           clean 목표 풀튜닝, 37,500 step
│   └── pretrained_dns/          출발점: 공식 MP-SENet DNS 가중치 (커밋 89932cf, MIT)
├── training/                  학습 방법
│   ├── train_ft.py              미세조정 (판별기 워밍업, 성형 목표, LoRA 옵션, 가중치 선택)
│   ├── train.sh                 변형별 학습 실행 (B_shaped | A_clean | B_lora16 | B_lora64)
│   ├── download_ext.sh, prep_ext.py   외부 잡음 다운로드·정리
│   ├── prepare_data.sh          학습 데이터 6만 개 + 성형 목표 + 가짜 새 잡음 평가셋
│   ├── make_dataset.py, make_pseudo_babble.py, make_shaped.py, shaping.py
│   └── lora.py
├── evaluation/                평가
│   ├── evaluate.sh              두 평가셋 추론 + 점수
│   ├── eval_pesq.py             PESQ-WB, SNR (pesq==0.0.4, wb)
│   └── results/                 파일별 점수 CSV (B_shaped, A_clean, B_lora16, B_lora64)
├── logs/                      학습 로그 (2,500 step마다 두 평가셋 점수)
├── docs/                      계획(README_GPU.md), 히든 잡음 근거(히든잡음_대응전략.md), 변경내역
└── LICENSE_MP-SENet
```

## 사용법

**환경**: Python 3.12 (3.12.7에서 확인), 패키지 버전은 `requirements.txt`에 고정했습니다. 새 가상환경에 설치하는 것을 권장합니다.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU가 없거나 CUDA 버전이 다르면 torch만 먼저 맞는 빌드로 설치하세요. 예 (CPU):
#   pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

# 추론: input/의 WAV(16 kHz mono)마다 같은 이름·같은 길이의 WAV를 output/에 씀 (기본 가중치 weights/B_shaped/g_best)
python inference.py --input input --output output

# 평가: 실제 Validation과 가짜 새 잡음 점수 → work/eval/<이름>/
export DATA_ROOT=<챌린지 데이터 폴더>      # train/, validation/ 포함
bash training/prepare_data.sh               # 가짜 새 잡음 평가셋이 필요하면 먼저 (학습 데이터도 함께 생성)
bash evaluation/evaluate.sh weights/B_shaped/g_best B_shaped
```

- GPU가 없으면 CPU로 돌아갑니다.
- 입력 폴더의 `.wav`만 처리합니다. 16 kHz mono가 아니면 오류를 냅니다.

## 학습 방법

```bash
export DATA_ROOT=<챌린지 데이터 폴더>
bash training/download_ext.sh      # 외부 잡음 → work/ext/curated
bash training/prepare_data.sh      # → work/dataset, work/pseudo_babble6
bash training/train.sh B_shaped    # → work/runs/B_shaped/g_best (약 3.5시간, RTX 5090)
```

- **출발점**: `weights/pretrained_dns/g_best_dns` (MP-SENet 공식 DNS 가중치)
- **학습 데이터**: 6만 개, 각 2초입니다.
  - 챌린지 Train 음성·잡음을 씁니다.
  - 합성 babble이 20%입니다(3–8명, 평가용 화자 10명은 제외).
  - 외부 사람 소리 잡음이 45%입니다. SNR은 절반을 대회 SNR ±2.5 dB에서, 나머지 절반을 −5~20 dB에서 뽑습니다.
- **목표**:
  - B는 `shaping.shape(clean, use_gate=False)`로 성형한 clean입니다(400 Hz 고역통과, −20 dB 하한 + 625 Hz 위 −29 dB 선반).
  - A는 clean 그대로입니다.
- **손실**: 공식 MP-SENet과 같습니다. 크기, 위상, 복소, 일관성, 시간 손실에 PESQ 판별기 0.05를 더합니다.
  - 판별기는 PESQ(진짜 clean, 출력)를 학습합니다.
  - DNS 공개본에는 판별기가 없어서, 처음 2,000 step은 판별기만 학습합니다.
- **최적화**: AdamW, lr 1e-4, 1,000 step마다 ×0.99, batch 4, 40,000 step입니다.
- **가중치 선택**: 2,500 step마다 실제 Validation과 가짜 새 잡음 점수를 재서, 둘의 평균이 가장 높은 가중치를 `g_best`로 저장합니다.
- **공식 코드와 다른 점**:
  - 공식 블록은 `MultiheadAttention(batch_first=False)`라서 배치 안 샘플끼리 어텐션이 섞입니다. 그래서 생성기를 샘플 하나씩 호출해 batch 1로 추론할 때와 같게 만들었습니다. 이렇게 하면 batch 4에서 나던 메모리 부족도 사라집니다.
  - 모델 구조와 가중치의 의미는 바꾸지 않았습니다.
  - 데이터를 읽을 때 librosa 대신 soundfile을 씁니다.
- **환경**: NVIDIA RTX 5090 32GB 1장, PyTorch 2.13 (CUDA 13.0)입니다. 변형당 약 3시간 27분이 걸렸습니다.

## 외부 데이터 (학습에만 사용)

| 코퍼스 | 쓴 부분 | 라이선스 |
|---|---|---|
| [ESC-50](https://github.com/karolpiczak/ESC-50) | snoring, crying_baby, coughing, laughing, breathing, sneezing (240개) | CC BY-NC 3.0 |
| [VocalSound](https://github.com/YuanGongND/vocalsound) 16 kHz | 6개 범주 각 400개 (2,400개) | CC BY-SA 4.0 |
| [DEMAND](https://zenodo.org/records/1227121) 16 kHz | PCAFETER, PRESTO, OMEETING (10초 조각 1,440개) | CC BY-SA 3.0 |
| [MP-SENet](https://github.com/yxlu-0102/MP-SENet) | 코드와 DNS 사전학습 가중치 | MIT |

- 히든 테스트 잡음 자체일 가능성이 높은 Hu 코퍼스 원본(N1–17, N83–93)과 NOISEX-92 babble은 쓰지 않았습니다.
- 히든 잡음을 이렇게 추정한 근거는 `docs/히든잡음_대응전략.md`에 있습니다.
