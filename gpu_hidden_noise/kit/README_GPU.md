# GPU 학습 키트 v2: 히든 테스트의 새 잡음 대응

목표는 히든 테스트에 새로 들어간 **사람 소리 잡음**에서도 PESQ-WB가 높은 대형 사전학습 모델을 만드는 것입니다. 해당 잡음은 군중, babble, 기침, 웃음, 코골이, 하품, 울음입니다. 만든 모델은 우리 하이브리드 파이프라인에서 두 곳에 들어갑니다. 하나는 **템플릿이 맞지 않는 파일**을 처리하는 경로이고, 다른 하나는 **템플릿 이득 보정용 음성 추정기**입니다.

## 0. 근거와 비교 기준 (이 노트북 CPU에서 측정)

- 학습·검증에 없는 잡음 번호는 공개 코퍼스 목록과 정확히 맞습니다.
  - Hu 100 nonspeech의 N1–17(crowd), N83–85(cough), N87(snore), N89–90(laugh), N91–92(yawn), N93(cry).
  - NOISEX-92의 babble(100명 식당 대화).
- 따라서 히든 테스트의 새 잡음은 거의 확실하게 사람 소리입니다.

| 평가셋 | PESQ-WB |
|---|---|
| 실제 Validation 164개, 현재 제출본 | 4.2262 |
| 가짜 새 잡음(아래 2번 스크립트), 잡음 그대로 | 1.337 |
| ㄴ 현재 제출본 | 2.344 |
| ㄴ 작은 Conformer + babble 섞어 학습(b1) 단독 | 2.377 |

작은 CPU 모델로는 babble에서 한계가 분명합니다. 그래서 대형 사전학습 모델이 필요합니다.

## 1. 학습 데이터 만들기: `make_dataset.py`

공식 SOTA 저장소들이 그대로 읽는 VoiceBank+DEMAND 형식으로 내보냅니다. 출력은 `clean/`, `noisy/`, `training.txt`, `validation.txt`, CMGAN용 `train|test/` 폴더입니다. Validation은 그대로 검증 목록에 들어가고 학습에는 섞이지 않습니다.

**넣을 외부 잡음.** 같은 범주이되 **다른 코퍼스**에서 가져옵니다. 다운로드 후 폴더째 `--ext_noise`에 넘기면 되고, 표본률은 자동으로 16 kHz로 맞춥니다.

| 코퍼스 | 쓸 부분 | 라이선스 |
|---|---|---|
| [FSD50K](https://zenodo.org/records/4060432) | Crowd, Chatter, Conversation, Laughter, Giggle, Cough, Sneeze, Breathing, Crying_and_sobbing, Applause, Cheering | CC BY 4.0 (클립별 라이선스 상이) |
| [VocalSound](https://github.com/YuanGongND/vocalsound) 16 kHz | laughter, sigh, cough, throat clearing, sneeze, sniff | CC BY-SA 4.0 |
| [Nonspeech7k](https://zenodo.org/records/6967442) | yawning, crying, laughing, coughing, breathing, sneezing | 표기 상충(BY-NC-SA / BY) — 확인 필요 |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | snoring, crying baby, coughing, laughing, breathing | CC BY-NC 3.0 |
| [WHAM! noise](http://wham.whisper.ai/) | 카페·식당·바 배경 소음 (16 kHz, 약 82 h) | CC BY-NC 4.0 |
| [MUSAN](https://www.openslr.org/17/) | speech → 합성 babble 재료, noise | CC BY 4.0 |
| [DEMAND](https://zenodo.org/records/1227121) | PCAFETER, PRESTO, OMEETING (16 kHz) | CC BY-SA 3.0 / BY 4.0 표기 |

- 화자 다양성이 필요하면 **외부 음성**(선택)으로 [Zeroth-Korean](https://www.openslr.org/40/)(CC BY 4.0, 105명, 51.6 h)을 씁니다.
- **조교 확인 전에는 쓰지 말 것**: Hu 코퍼스 원본의 N1–17, N83–85, N87, N89–93과 NOISEX-92 babble 원본. 히든 테스트 잡음 그 자체일 가능성이 높아서, 학습에 쓰면 시험 잡음 유출이 됩니다. 외부 데이터 허용 규칙과는 별개 문제입니다.

```bash
python make_dataset.py --data <deep_learning_noise_reduction_challenge> --out dataset \
  --ext_noise fsd50k_human/ vocalsound16k/ esc50_human/ wham_noise/tr/ musan/noise/ \
  --ext_speech zeroth_korean/train/ --n 60000 --seg 2.0 --p_ext 0.45 --p_babble 0.2
```

합성 babble은 3–8명입니다. 우리 학습 화자 중 마지막 10명은 평가용 babble 화자라서 학습 babble에는 쓰지 않습니다. 섞을 때 SNR의 절반은 대회 SNR(0/5/10/15 dB ±2.5)에서, 나머지 절반은 −5~20 dB 균등분포에서 뽑습니다. 섞인 내역은 `mix_log.csv`에 남습니다.

## 2. 평가 세트: `make_pseudo_babble.py`, `eval_pesq.py`

```bash
python make_pseudo_babble.py --data <데이터 폴더> --out pseudo_babble6          # Validation 음성 + 학습에 안 쓴 10명 babble
python eval_pesq.py --data <데이터 폴더> --out <Validation 출력 폴더>             # 실제 Validation
python eval_pesq.py --clean pseudo_babble6/clean --out <가짜 새 잡음 출력 폴더>    # 가짜 새 잡음
```

**가중치 선택 기준**: 실제 Validation과 가짜 새 잡음 두 점수를 모두 기록하고, 둘의 평균으로 고릅니다.

## 3. 모델 (사전학습 가중치에서 미세조정)

| 순위 | 모델 | 가중치 | 장점 | 주의 |
|---|---|---|---|---|
| 1 | [MambAttention](https://github.com/NikolaiKyhne/MambAttention) | `seed4321_DNS.pth` (DNS) | 학습 밖 잡음(babble 포함)에서 MP-SENet·SEMamba보다 높게 보고됨. DNS 3.67 | mamba-ssm 빌드 필요, 판별기 미공개 |
| 2 | [MP-SENet](https://github.com/yxlu-0102/MP-SENet) | `best_ckpt/g_best_dns` | 순수 PyTorch라 T4·Colab 가능, DNS 3.62 | 판별기 미공개(새로 학습해야 함). README의 `batch_first=True` 수정 권장 |
| 3 | [SEMamba](https://github.com/RoyChao19477/SEMamba) | `vd.pth` + `pretrained_discriminator.pth` | 판별기까지 공개돼 손이 제일 덜 감 | 학습 밖 근거가 약함, mamba-ssm·CUDA 12 필요 |
| 대안 | [MossFormerGAN_SE_16K](https://github.com/modelscope/ClearerVoice-Studio) | 생성기 + 판별기 + 미세조정 스크립트 | 대규모 데이터로 학습, DNS 3.57 | Apache, 구조가 큼 |

**미세조정 레시피** (조사 기준)
- DNS 체크포인트에서 시작합니다. lr 1e-4, 2초 구간, batch 4로 하고, 메모리가 부족하면 batch 2 + gradient accumulation을 씁니다.
- 30k–50k step입니다. 4090급 GPU에서 MP-SENet 약 18 h, SEMamba·MambAttention 약 9–10 h가 걸립니다.
- **PESQ 판별기**를 유지합니다(빼면 MP-SENet 3.60 → 3.44). 판별기가 없는 모델은 처음 2k step 동안 판별기만 학습시켜 데웁니다.
- 두 변형을 학습합니다.
  - (A) clean 목표.
  - (B) **PESQ 성형 목표**: 목표 clean에 400 Hz 고역통과(하한 −20 dB)와 625 Hz 위 −29 dB 선반을 겁니다. `shaping.py`의 `shape(clean, use_gate=False)`를 쓰면 됩니다. 우리 실험에서 성형은 NOISEX와 babble 모두에서 크게 올랐습니다(딥러닝 단독 2.17 → 2.83).

## 3-1. LoRA 옵션 (풀튜닝과 비교 권장)

**왜 시험하나**
- DNS 사전학습 모델의 폭넓은 잡음 지식을 대부분 얼려 두고 일부만 학습합니다(학습 파라미터 수 %).
- 그래서 우리 데이터(잡음 88종, 화자 35명)에 과적합해 **처음 보는 잡음에 대한 일반화를 잃을 위험**이 줄어듭니다. 히든에는 새 잡음이 있으므로 이 점이 중요합니다.
- 메모리가 적게 들어 batch를 키울 수 있습니다.

**CPU 예비 실험** (작은 Conformer 715만 파라미터, 같은 출발점·같은 과제·4,000 step)

| 방식 | 학습 파라미터 | 실제 Validation | 가짜 새 잡음 |
|---|---|---|---|
| 풀튜닝 | 100% | 2.960 | 2.328 |
| LoRA r=8 | 4% | 2.930 | 2.291 |

- 작은 모델에서는 LoRA가 4%의 파라미터로 풀튜닝 점수의 99%를 냈지만, 넘지는 못했습니다.
- 이 출발 모델은 우리 데이터로만 학습돼서, 지켜야 할 사전지식이 거의 없었습니다.
- LoRA가 이길 수 있는 경우는 **DNS로 사전학습된 대형 모델에서 처음 보는 잡음 성능을 지킬 때**입니다. 그래서 GPU에서는 아래처럼 반드시 함께 비교합니다.

**적용 방법** (`lora.py`, 추가 패키지 없음)
- 모든 `nn.Linear`, 1×1 Conv, `nn.MultiheadAttention`의 입력 투영에 저랭크 갱신 W + (α/r)·B·A를 붙입니다.
- 저장할 때는 원래 가중치에 합쳐서, 추론 코드는 그대로 씁니다.

```python
from lora import apply_lora, merged_state_dict
generator.load_state_dict(torch.load("best_ckpt/g_best_dns")["generator"])   # 사전학습 가중치 먼저
n, trainable, total = apply_lora(generator, r=16, alpha=32, train_norms=True)   # 나머지는 자동으로 얼림
optim_g = torch.optim.AdamW([p for p in generator.parameters() if p.requires_grad], lr=5e-4)
...
torch.save({"generator": merged_state_dict(generator)}, "g_lora_merged")      # 원래 형식으로 저장
```

**권장 비교** (같은 데이터, 같은 step 수)
- 풀튜닝: lr 1e-4.
- LoRA r=16: lr 5e-4. 정규화·bias도 학습합니다(`train_norms=True`).
- (선택) LoRA r=64.

선택 기준은 **실제 Validation과 가짜 새 잡음의 평균**입니다. LoRA의 장점은 주로 가짜 새 잡음 점수에서 드러날 것으로 예상합니다.

**응용 아이디어: 잡음 계열별 어댑터**
- 사람 소리·babble용 어댑터와 NOISEX용 어댑터를 따로 학습합니다.
- 추론할 때는 우리 템플릿 매칭 결과로 골라 씁니다. 예를 들어 매칭이 없고 말소리형이면 사람 소리 어댑터를 씁니다.
- 어댑터는 크기가 작아서 저장소 용량 부담이 거의 없습니다.

## 4. 돌려줄 것

1. 최고 가중치와 설정 파일(학습 step, 선택 근거 포함).
2. 실제 Validation 164개의 출력 WAV 폴더.
3. 가짜 새 잡음 164개의 출력 WAV 폴더.
4. 학습 로그.
5. 보고서용 기록: 외부 데이터 출처·버전·라이선스·사용 범위(학습만), 사전학습 가중치 출처와 커밋, GPU 종류와 학습 시간.

받으면 우리 쪽에서 하이브리드에 넣어 최종 검증합니다. 넣는 곳은 템플릿이 없는 파일 경로, NOISEX 부분 일치의 나머지 구간, 음성 추정기입니다.

## 부록: 이 키트의 다른 파일

`train.py`, `models.py`, `common.py`, `shaping.py`는 우리가 CPU에서 쓰던 학습 코드입니다(프레임 Conformer, MP-SENet 축소판, `--target_shape`, `--babble`). 대형 모델을 못 돌릴 때의 대안입니다.
