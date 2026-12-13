"""7차(최종) 제출 추론. 이 파일 하나만 실행하면 됩니다.

  python inference.py                       # = --input input --output output
  python inference.py --input <noisy 폴더> --output <출력 폴더> [--routes routes.csv] [--no_pf]

처리 내용은 inference_max.py와 같습니다(설정: max_config.json).
  - 학습셋(train) 잡음 템플릿과 정확히 일치하는 Nonspeech 파일: 템플릿 차감 (5차와 같음)
  - 일부·근사 일치, NOISEX 일치: 템플릿을 뺀 신호에 GAP-URGENet Predictor(flip TTA) + 성형 + PESQ 후처리망 4개 평균
  - 일치 없음(처음 보는 잡음 포함): GAP-URGENet Predictor(flip TTA) + 성형 + PESQ 후처리망 4개 평균
--no_pf: 후처리망을 끈 비교용 출력. 비교용 이전 회차: 4차 딥러닝 단독 = inference_dl.py, 5차 = inference_hybrid.py
"""
import os
# 템플릿 매칭 프로세스가 수치 라이브러리 스레드를 1개씩 쓰도록 numpy를 불러오기 전에 정한다.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_model(path, device):
    """GAP Predictor 불러오기 (inference_hybrid.py가 이 이름으로 가져다 씀)."""
    import torch
    from model.tfgridnet import TFGridNet
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = TFGridNet(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def main():
    from inference_max import main as run
    run()


if __name__ == "__main__":
    main()
