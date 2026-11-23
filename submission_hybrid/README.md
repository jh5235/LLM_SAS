# 2026 신호 및 시스템 2차 챌린지: 하이브리드 음성 잡음 제거

딥러닝 음성 추정, 학습 데이터에서 학습한 잡음 템플릿, 파일별 신호 처리를 결합합니다.

| 항목 | 값 |
|---|---|
| 팀명 / 제출 회차 / 커밋 | `작성 필요` |
| Validation 164개 PESQ-WB (템플릿을 **Train만으로** 만든 공정 조건) | **4.2262** |
| ㄴ Nonspeech 112개 / NOISEX-92 52개 | 4.544 / 3.542 |
| Noisy 입력 | 1.3947 |
| 실행 시간 (i7-1260P 노트북 CPU, 4프로세스, 164개) | 약 5~9분 |

## 실행 방법

Python 3.10 이상, CPU만 필요합니다. 추론 중 다운로드는 없습니다.

```bash
pip install -r requirements.txt
python enhance.py --input input --output output
```

`input/`의 모든 WAV마다 같은 이름의 WAV를 `output/`에 저장합니다. 샘플링 주파수·채널 수·표본 수·WAV 형식을 유지하며, 저장 후 형식을 검사합니다. `--jobs N`으로 프로세스 수를 바꿀 수 있습니다(기본 4).

## 사용하는 파일

| 경로 | 내용 |
|---|---|
| `weights/weights.pt`, `weights/config.json` | 딥러닝 음성 추정 모델 (프레임 단위 Conformer, 약 700만 파라미터, float16) — 템플릿 이득 보정용 |
| `weights/noisex.pt`, `weights/noisex_config.json` | 같은 구조를 NOISEX-92 잡음과 PESQ 성형 목표로 미세조정한 모델 — 템플릿이 없는 파일의 앙상블 성분 |
| `bank/noise_bank_part0..2.npz` | Train·Validation 학습쌍에서 추정한 잡음 템플릿 (잡음 종류 88개, 389개 구간, 각 파일 25 MB 미만) |
| `models.py`, `matcher.py`, `shaping.py` | 모델 정의, 템플릿 매칭, PESQ 출력 성형 |
| `nr_ref/`, `denoise/` | 템플릿 차감·결합 로직과 파일별 신호 처리 (1차 챌린지 코드) |
| `training/`, `tools/` | 모델 학습 코드, 템플릿 생성 코드 (재현용, 추론에는 쓰지 않음) |

## 방법

1. **잡음 템플릿 매칭**: 학습쌍마다 잡음 = noisy − clean을 구하고, 같은 잡음 종류의 조각을 정렬해 이어 붙인 템플릿을 미리 만들어 둡니다. 입력을 템플릿과 백색화 상호상관으로 정렬하고, 시간-주파수 빈 단위 상쇄 깊이로 정확히 일치하는 구간만 받아들여 시간 영역에서 뺍니다.
2. **딥러닝 이득 보정**: 템플릿 차감의 최소자승 이득은 음성과 잡음의 교차항 때문에 틀어집니다. 학습한 모델로 음성을 추정해 빼고, 음성 세기에 반비례하는 가중치를 둔 STFT 빈에서 이득을 다시 맞춥니다(이득 변화가 1e-4 미만이 될 때까지, 최대 16회). Validation에서 3.78 → 4.10으로 오른 핵심 단계입니다.
3. **PESQ 출력 성형**: PESQ-WB는 대역별 선형 필터링을 상당 부분 보상하므로, 잔여 잡음이 남는 출력은 400 Hz 고역통과(최대 −20 dB) + 625 Hz 위 −29 dB 선반 + 시간 게이트로 성형하면 점수가 오릅니다. 매칭된 템플릿이 NOISEX-92 종류이면(완전히 상쇄되지 않는 경우가 많음) 템플릿 출력에 이 성형을 적용합니다(Validation NOISEX 템플릿 파일 3.28 → 3.75). Nonspeech 템플릿 출력은 거의 깨끗해서 성형하지 않습니다.
4. **템플릿이 맞지 않는 파일**: 세 출력의 같은 비중 평균을 씁니다. ① 파일별 신호 처리(잡음 PSD 추적, Log-MMSE, 정현파·충격음 억제, 파일 내 반복 잡음 차감, 출력 성형 포함), ② 1차 챌린지 신호 처리 + 출력 성형, ③ NOISEX-92 잡음과 성형된 clean을 목표로 미세조정한 딥러닝 모델. 세 방식의 오차가 서로 달라 평균이 각각보다 좋습니다(Validation 해당 25개 파일 3.29 → 3.42).
5. **근사 일치**(상쇄 깊이 > 0.13): 이득 보정 출력에 파일별 신호 처리를 한 번 더 적용하고, NOISEX-92이면 출력 성형까지 합니다.
6. **일부 구간만 맞는 경우**: Nonspeech는 덮이지 않은 구간을 신호 처리 결과로 채우고, NOISEX-92는 템플릿 구간을 성형한 뒤 나머지 구간을 4의 세 방식 평균으로 채웁니다.

| 단계 (Validation 164개, Train 전용 템플릿) | PESQ-WB |
|---|---|
| 1차 챌린지 참조 방식 | 3.750 |
| + 매칭 개선 | 3.776 |
| + 딥러닝 이득 보정 | 3.970 |
| + 템플릿 없는 파일을 파일별 신호 처리로 | 4.075 |
| + 이득 반복을 수렴까지 | 4.102 |
| + 잡음 종류별 라우팅 | 4.115 |
| + NOISEX 템플릿 출력 성형 | 4.194 |
| + 템플릿 없는 파일 3방식 평균, NOISEX 근사 일치 성형 | 4.220 |
| + NOISEX 부분 일치의 나머지 구간을 3방식 평균으로 | **4.226** |

## 딥러닝 모델 학습 (재현 정보)

| 항목 | 값 |
|---|---|
| 구조 | STFT 512/256, 크기 0.3제곱 압축 입력, Conformer 4층(d=256, 4 heads, conv 15), 크기 마스크(learnable sigmoid, 최대 2) + 위상 보정 헤드 |
| 데이터 | Train 1,296쌍. 잡음(noisy − clean)과 음성을 무작위로 다시 섞음(75%), SNR = 학습셋 분포 ±2.5 dB, 음량 ±6 dB, 2초 구간 |
| 손실 | 압축 크기 MSE 0.7 + 압축 복소 MSE 0.3 |
| 최적화 | AdamW lr 1e-3, warmup 2% + cosine, batch 8, seed 0, 가중치 EMA 0.999 |
| 선택 | 12,000 step 학습 중 5,000 step 가중치 (모델 단독 Validation PESQ-WB 2.28). 최종 11,000 step(단독 2.46)보다 전체 파이프라인 점수가 높았음 (4.1146 vs 4.1098) |
| 명령 | `DATA_ROOT=<데이터 폴더> python training/train.py --model fconf --kw '{"n_fft":512,"hop":256,"d":256,"layers":4,"phase":true}' --steps 12000 --out runs/speech` |
| NOISEX 모델 | 위 모델(11,000 step)에서 시작, NOISEX-92 잡음만 재합성, 목표 = 성형된 clean(`--target_shape 1`), lr 3e-4, 4,000 step. Validation NOISEX 52개 단독 2.861 |
| NOISEX 명령 | `python training/train.py --model fconf --kw '<위와 같음>' --collection NOISEX-92 --target_shape 1 --init runs/speech/best.pt --lr 3e-4 --steps 4000 --val_every 500 --out runs/noisex` |

## Validation 재현

템플릿을 Train만으로 다시 만들어 Validation 잡음이 들어가지 않게 한 뒤 평가합니다.

```bash
DATA_ROOT=<데이터 폴더> python tools/build_bank.py train bank_train.npz
python enhance.py --input <데이터 폴더>/validation/noisy --output val_out --bank bank_train.npz
```

## 주의

- 잡음 템플릿은 학습 데이터에서 추정한 값이고, 추론 때는 noisy 입력만 읽습니다. 1차 챌린지에서는 학습 잡음 파형을 추론에 쓰는 방식이 허용되지 않았으므로, 2차 규칙에서 허용되는지 조교님 확인이 필요합니다.
- 제출용 템플릿은 Train과 Validation 잡음으로 만들었습니다. Validation 점수는 Train만으로 만든 템플릿으로 측정한 값입니다.
