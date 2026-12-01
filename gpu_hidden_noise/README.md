# 히든 새 잡음 대응 (2차 제출 추가분)

1차 제출(`bd87d2b`) 이후에 한 작업만 이 폴더에 모았습니다. 기존 폴더(`submission_hybrid/`, `gpu_kit/`, `se_lab/`)는 바꾸지 않았습니다.

| 폴더 | 내용 |
|---|---|
| `kit/` | GPU 학습 키트 v2: 학습 데이터 생성(`make_dataset.py`), 가짜 새 잡음 평가셋(`make_pseudo_babble.py`), 평가(`eval_pesq.py`), LoRA(`lora.py`), 계획(`README_GPU.md`), 근거(`히든잡음_대응전략.md`), 변경 내역 |
| `mpsenet_ft/` | MP-SENet 미세조정 결과: 코드, 가중치(`weights/B_shaped/g_best` 추천), 학습 로그, 파일별 점수, 실행 스크립트 |

결과 요약은 저장소 맨 위 `README.md`의 "GPU 실험 2"에 있고, 자세한 내용은 `mpsenet_ft/README.md`에 있습니다.

```bash
cd gpu_hidden_noise/mpsenet_ft
python inference.py --checkpoint_file weights/B_shaped/g_best --input_noisy_wavs_dir <noisy 폴더> --output_dir <출력 폴더>
python ../kit/eval_pesq.py --data <챌린지 데이터 폴더> --out <출력 폴더>      # 실제 Validation 점수
```
