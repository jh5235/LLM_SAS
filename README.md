# 2026 신호 및 시스템 2차 챌린지: 하이브리드 음성 잡음 제거

딥러닝 음성 추정, 학습 데이터에서 만든 잡음 템플릿, 파일별 신호 처리를 결합한 단일 채널 음성 잡음 제거기입니다.
최종 제출 코드는 `submission_hybrid/`입니다.
히든 테스트의 새 잡음(사람 소리)에 대비해 GPU로 미세조정한 MP-SENet은 `gpu_hidden_noise/`에 있습니다. 아래 [GPU 실험 2](#gpu-실험-2-히든-새-잡음-대응-mp-senet-미세조정-제출본-미포함)를 보세요.

## 최종 결과

Validation 164개 PESQ-WB입니다. 잡음 템플릿을 **Train만으로** 만들어 Validation 잡음이 섞이지 않은 공정 조건에서 쟀습니다.

| 구분 | 파일 수 | Noisy 입력 | **제출본** |
|---|---|---|---|
| **전체** | 164 | 1.3947 | **4.2262** |
| Nonspeech | 112 | 1.447 | 4.544 |
| NOISEX-92 | 52 | 1.282 | 3.542 |

- 정리한 저장소로 다시 실행해서 같은 점수(4.2262)가 나오는 것을 확인했습니다 (2026-11-23).
- 템플릿 매칭: 164개 중 139개 매칭, 25개는 템플릿 없음
- PESQ 계산 실패(NaN): 0개

### 5-fold 안정성 (Validation 164개)

Nonspeech/NOISEX-92 비율을 맞춰 5등분하고, 무작위 분할을 10번 반복해서 집계했습니다.
모델과 템플릿은 다시 만들지 않았고, 위 점수를 fold로 나눠 흩어짐만 본 것입니다.

| | 전체 | Nonspeech | NOISEX-92 |
|---|---|---|---|
| fold 간 표준편차 (평균) | 0.066 | 0.042 | 0.183 |
| fold 최저 ~ 최고 | 4.064 ~ 4.319 | 4.430 ~ 4.632 | 3.273 ~ 3.950 |

전체 평균의 불확실성은 약 ±0.03(0.066/√5)입니다. 이보다 작은 개선폭은 분할에 따라 뒤집힐 수 있습니다.

### NOISEX-92 잡음 종류별 (Validation)

| 잡음 | PESQ-WB | 개수 | 잡음 | PESQ-WB | 개수 |
|---|---|---|---|---|---|
| machinegun | 2.89 | 1 | white | 3.61 | 5 |
| pink | 2.99 | 5 | destroyerengine | 3.66 | 5 |
| leopard | 3.09 | 2 | destroyerops | 3.76 | 5 |
| buccaneer2 | 3.10 | 4 | volvo | 3.79 | 3 |
| hfchannel | 3.44 | 4 | buccaneer1 | 3.81 | 5 |
| m109 | 3.47 | 3 | factory1 | 3.85 | 2 |
| factory2 | 3.58 | 3 | f16 | 3.90 | 5 |

## 폴더 구조

```
00_git/
├── README.md                  ← 이 문서
├── submission_hybrid/         ← ★ 최종 제출 코드
├── gpu_kit/                   ← GPU 학습 키트 (MP-SENet + PESQ 판별기, NOISEX 전용)
├── se_lab/                    ← 실험 코드와 기록
└── gpu_hidden_noise/          ← 히든 새 잡음 대응 (2차 제출 추가분)
    ├── kit/                   ← GPU 학습 키트 v2: 데이터 생성, 평가, LoRA, 히든 잡음 대응 전략
    └── mpsenet_ft/            ← MP-SENet 미세조정: 코드, 가중치, 로그, 결과
```

### `submission_hybrid/` (제출본)

```
submission_hybrid/
├── enhance.py           진입점. 전체 흐름과 파일별 경로 선택
├── matcher.py           잡음 템플릿 매칭: 백색화 상호상관 정렬, 상쇄 깊이, 시간 영역 차감
├── lag_refine.py        지연+이득 동시 보정 (LAG_REFINE=1일 때만, 기본은 꺼짐)
├── shaping.py           PESQ 출력 성형: shape() = 400 Hz 고역통과 + 625 Hz 위 −29 dB 선반 + 시간 게이트
├── models.py            딥러닝 모델 정의 (FrameConformer 등)
├── requirements.txt
├── weights/
│   ├── weights.pt, config.json               음성 추정 Conformer (템플릿 이득 보정용)
│   └── noisex.pt, noisex_config.json         NOISEX + 성형 목표로 미세조정한 Conformer (앙상블 성분)
├── bank/noise_bank_part0..2.npz              잡음 템플릿 (88종, Train+Validation으로 만든 제출용)
├── denoise/             2차용 파일별 신호 처리
│   ├── pipeline.py        폴더 단위 처리
│   ├── single_rules.py    템플릿 없는 파일용 규칙
│   ├── dsp.py, ridge.py   잡음 PSD 추적, Log-MMSE, 고역대 순음 억제
│   ├── repeat.py, xmatch.py, xcancel.py   파일 내 반복 잡음 검출·차감
│   └── final.py           최종 단계, 구간 이어 붙이기
├── nr_ref/              1차 챌린지 신호 처리
│   ├── pipeline.py        enhance_signal(): 1차 전체 신호 처리
│   ├── core.py            STFT, 잡음 추정(MMSE-SPP, IMCRA), Wiener/Log-MMSE 이득
│   ├── refnoise.py        템플릿 저장·불러오기, 조각 이어 붙이기
│   └── repet.py, tonal.py, mfmvdr.py      반복 잡음, 순음 제거, MVDR
├── training/            모델 학습 코드 (재현용, 추론에는 안 씀)
└── tools/build_bank.py  템플릿 생성 (재현용)
```

## 처리 흐름

```
입력 WAV
 ├─[1/3] 파일별 신호 처리 (denoise/)                    → F
 ├─[2/3] 템플릿 매칭 (matcher.cancel2)                  → 차감 결과, 덮인 비율, 상쇄 깊이, NOISEX 여부
 └─[3/3] 딥러닝 이득 보정 + 경로 선택
```

| 경우 | 처리 |
|---|---|
| A. 템플릿 없음 | 3방식 앙상블 (아래) |
| B. 템플릿 일치, Nonspeech | 이득 보정 후 차감. 덮이지 않은 구간은 신호 처리 결과로 채움 |
| C. 템플릿 일치, NOISEX-92 | B와 같고 마지막에 PESQ 성형 |
| D. 근사 일치 (상쇄 깊이 > 0.13) | 이득 보정 후 차감 → 1차 신호 처리 한 번 더 → NOISEX면 성형 |
| E. NOISEX-92 일부 구간만 일치 | 덮인 구간은 차감 후 성형, 나머지는 3방식 앙상블 |

- **딥러닝 이득 보정 (B~E)**: `weights.pt`로 음성을 추정해 빼고, 음성 세기에 반비례하는 가중치를 둔 STFT 빈에서 템플릿 이득을 다시 맞춥니다. 이득 변화가 1e-4 미만이 될 때까지 최대 16회 반복합니다. 최소자승 이득이 음성-잡음 교차항 때문에 틀어지는 것을 막는 단계입니다(3.78 → 4.10).
- **3방식 앙상블 (A, E)**: 세 출력을 같은 비중으로 평균합니다.
  ```python
  y = (F + shape(dsp_x) + gate(speech(x, net_nx))) / 3.0
  ```
  | 성분 | 방식 | 후처리 |
  |---|---|---|
  | `F` | 2차용 파일별 신호 처리 (`denoise/`) | 자체 성형 포함 |
  | `dsp_x` | 1차 챌린지 신호 처리 (`nr_ref/`) | `shape()` |
  | `speech(x, net_nx)` | `noisex.pt` Conformer | `gate()` |

  세 방식의 오차가 서로 달라 평균이 각각보다 좋습니다(해당 25개 파일 3.29 → 3.42).
- **PESQ 성형**: PESQ-WB는 대역별 선형 필터링을 상당 부분 보상하므로, 잔여 잡음이 남는 출력은 저역과 고역을 깎으면 점수가 오릅니다.

## 딥러닝 모델

| 모델 | 구조 | 학습 | 단독 PESQ-WB | 역할 |
|---|---|---|---|---|
| `weights.pt` | FrameConformer: STFT 512/256, 4층, d=256, 4 heads, conv 15, 크기 마스크 + 위상 보정, 약 715만 파라미터 | Train 1,296쌍, 12,000 step 중 5,000 step 가중치 | 2.28 (전체) | 이득 보정용 음성 추정 |
| `noisex.pt` | 같은 구조 | 위 모델 11,000 step에서 시작, NOISEX만, 성형 목표, lr 3e-4, 4,000 step | 2.861 (NOISEX) | 앙상블 성분 |

공통 학습 조건:
- 데이터: 음성과 잡음(noisy − clean)을 무작위로 다시 섞음(75%), SNR은 학습셋 분포 ±2.5 dB, 음량 ±6 dB, 2초 구간
- 손실: 압축 크기 MSE 0.7 + 압축 복소 MSE 0.3
- 최적화: AdamW, warmup 2% + cosine, batch 8, EMA 0.999

## 실행 방법

Python 3.10 이상, CPU만 필요합니다. 추론 중 다운로드는 없습니다.

```bash
cd submission_hybrid
pip install -r requirements.txt
python enhance.py --input input --output output --jobs 4
```

`input/`의 모든 WAV마다 같은 이름의 WAV를 `output/`에 저장합니다. 샘플링 주파수, 채널 수, 표본 수, WAV 형식을 유지합니다.

### Validation 재현 (공정 조건)

데이터 폴더(`train/`, `validation/`과 `samples.csv` 포함)를 `DATA_ROOT`로 지정합니다.
`SE_CACHE`를 저장소 밖으로 두면 데이터 캐시(약 475 MB)가 저장소에 생기지 않습니다.

```bash
cd submission_hybrid
export DATA_ROOT=/path/to/data SE_CACHE=/tmp/se_cache PYTHONDONTWRITEBYTECODE=1
python tools/build_bank.py train /tmp/bank_train.npz        # Train만으로 템플릿 생성 (약 30초)
python enhance.py --input $DATA_ROOT/validation/noisy --output /tmp/val_out \
       --bank /tmp/bank_train.npz --jobs 16                 # 16프로세스 약 7분
```

PESQ-WB는 `pesq==0.0.4`의 `pesq(16000, clean, output, "wb")`를 파일마다 계산해 164개를 산술평균합니다.
`se_lab/eval_folder.py`로도 잴 수 있지만, 이 스크립트는 데이터 경로가 `00_git/deep_learning_noise_reduction_challenge/`로 고정돼 있어서 그 위치에 데이터 폴더 링크가 필요합니다.

## 점수 변화 (Validation, Train 전용 템플릿)

| 단계 | PESQ-WB |
|---|---|
| TA 예제 CNN | 1.692 |
| 1차 챌린지 참조 방식 재현 | 3.750 |
| + 템플릿 매칭 개선 | 3.776 |
| + 딥러닝 음성 추정으로 템플릿 이득 보정 | 3.970 |
| + 템플릿 없는 파일을 파일별 신호 처리로 | 4.075 |
| + 이득 반복을 수렴까지 | 4.102 |
| + 잡음 종류별 라우팅 | 4.115 |
| + NOISEX 템플릿 출력에 PESQ 성형 | 4.194 |
| + 템플릿 없는 파일은 3방식 평균, NOISEX 근사 일치 성형 | 4.220 |
| + NOISEX 부분 일치의 나머지 구간을 3방식 평균으로 | **4.226** |

## GPU 실험 1: MP-SENet NOISEX 전용 모델 (제출본 미포함)

`gpu_kit/`으로 RTX 5090에서 학습했습니다. MP-SENet 원본 크기(n_fft 400, hop 100, c 64, 4블록, 약 205만 파라미터)에 PESQ 판별기 손실(0.05)을 더했고, batch 4, lr 5e-4, 60,000 step으로 학습했습니다.

| 설정 | Validation NOISEX 52개 단독 PESQ-WB | 최고점 step | 학습 시간 |
|---|---|---|---|
| 성형 목표 (`--target_shape 1`) | **3.330** | 60,000 | 7.1 h |
| 성형 없음 (clean 목표) | 2.759 | 22,000 | 6.9 h |
| 참고: 제출본 `noisex.pt` | 2.861 | | |
| 참고: NOISEX 신호 처리 기준점 | 2.909 | | |

- 같은 Validation으로 최고점을 골랐기 때문에 3.330은 약간 높게 나온 값일 수 있습니다.
- 가중치는 이 저장소 밖(`gpu_kit/runs/mpsenet_noisex_shape/best.pt`)에 있습니다.
- 앙상블 성분인 `noisex.pt`를 이 모델로 바꾸면 경우 A, E의 NOISEX 파일 점수가 오를 가능성이 있습니다. 아직 바꿔서 평가하지 않았습니다.

## GPU 실험 2: 히든 새 잡음 대응 MP-SENet 미세조정 (제출본 미포함)

히든 테스트의 새 잡음은 학습·검증에 없는 사람 소리(군중, babble, 기침, 웃음, 코골이, 하품, 울음)로 추정됩니다. 근거는 `gpu_hidden_noise/kit/히든잡음_대응전략.md`에 있습니다.
이에 대비해 DNS로 사전학습된 MP-SENet(`g_best_dns`)을 사람 소리 잡음이 섞인 데이터로 미세조정했습니다. 자세한 내용은 `gpu_hidden_noise/mpsenet_ft/README.md`에 있습니다.

| 시스템 | 실제 Validation 164 | 가짜 새 잡음 164 | 평균 |
|---|---|---|---|
| 잡음 그대로 | 1.395 | 1.337 | 1.366 |
| MP-SENet DNS 가중치 그대로 | 3.176 | 2.293 | 2.734 |
| 제출본 (하이브리드) | **4.226** | 2.344 | 3.285 |
| clean 목표 풀튜닝 | 3.304 | 2.720 | 3.012 |
| **PESQ 성형 목표 풀튜닝** (`weights/B_shaped/g_best`) | 3.679 | **3.262** | **3.470** |
| 성형 목표 + LoRA r16 / r64 | 3.637 / 3.657 | 3.205 / 3.191 | 3.421 / 3.424 |

- **가짜 새 잡음**: Validation 음성에 학습에 쓰지 않은 Train 화자 10명으로 만든 babble을 섞은 세트입니다(`gpu_hidden_noise/kit/make_pseudo_babble.py`).
- **학습 조건**: RTX 5090 1장, 40,000 step, 변형당 약 3.5시간입니다.
  - 외부 잡음은 ESC-50, VocalSound, DEMAND를 썼고 학습에만 사용했습니다.
  - Hu 코퍼스 원본과 NOISEX babble은 쓰지 않았습니다.
- **LoRA**: 풀튜닝보다 유의하게 낮았습니다(짝지은 차이 −0.02~−0.07, 95% 구간이 0을 넘지 않음).
- 단독 모델로는 실제 Validation에서 제출본보다 낮습니다. 그래서 하이브리드의 **템플릿이 없는 파일 경로**에 넣는 용도입니다. **아직 `submission_hybrid/`에 통합해 평가하지 않았습니다.**
- 가짜 새 잡음의 babble은 학습용 합성 babble과 같은 코퍼스(다른 화자)라서 점수가 낙관적일 수 있습니다.
- 성형 목표 모델의 출력 SNR은 약 2.3 dB입니다. 보조 지표 표에 함께 적어야 합니다.

```bash
cd gpu_hidden_noise/mpsenet_ft
python inference.py --checkpoint_file weights/B_shaped/g_best --input_noisy_wavs_dir <noisy 폴더> --output_dir <출력 폴더>
```

- 입력 폴더의 `.wav`(16 kHz mono)마다 같은 이름·같은 길이의 WAV를 출력 폴더에 씁니다.
- 이 저장소를 새로 clone해서 실행하면 위 점수가 그대로 나오는 것을 확인했습니다(2026-12-01).

## 시도했지만 뺀 것

- 2D 시간-주파수 모델(MP-SENet, DPCRN 축소판)을 CPU에서 학습: epoch당 25~53분이 걸려 GPU 키트로 넘김
- Band-split RNN: 프레임 Conformer보다 학습이 3배 느림
- 딥러닝으로 음성 제거 후 다시 매칭: 3.81로 하락
- 신호 처리 출력의 딥러닝 후처리: 약 2.2로 신호 처리 단독(2.91)보다 낮음
- 순음 제거기: +0.002
- 지연 재보정: ±0.001
- 품질 지표로 파일별 출력 선택: 판별력 없음

## `se_lab/` (실험 기록)

| 경로 | 내용 |
|---|---|
| `*.py` | 학습, 평가, 하이브리드 조합, 분석 스크립트 |
| `runs/*/log.jsonl` | 모델 학습 기록 (r1~r3, s1~s2 등) |
| `logs/*.log` | 실행 로그 |
| `analysis/*.csv` | 파일별 점수, 경로 선택 평가, 잡음 종류 분석 |

체크포인트와 중간 출력 WAV·npz는 용량 때문에 포함하지 않았습니다.

## 주의

- 잡음 템플릿은 학습 데이터에서 추정한 값이고, 추론 때는 noisy 입력만 읽습니다. 1차 챌린지에서는 학습 잡음 파형을 추론에 쓰는 방식이 허용되지 않았으므로 2차 규칙에서 허용되는지 조교 확인이 필요합니다.
- 제출용 템플릿(`bank/`)에는 Train과 Validation 잡음이 모두 들어 있습니다. 위의 Validation 점수는 Train만으로 만든 템플릿으로 잰 값입니다.
- `submission_hybrid/README.md`의 팀명, 제출 회차, 커밋은 직접 채워야 합니다.
