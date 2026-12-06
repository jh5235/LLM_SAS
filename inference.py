"""추론: GAP-URGENet Predictor(TF-GridNet) + PESQ 성형 후처리.
  python inference.py --input <noisy 폴더> --output <출력 폴더> [--ckpt weights/Predictor.pt] [--no_shape]
입력: 16 kHz 모노 WAV. 출력: 같은 파일명, 같은 표본 수, 16-bit PCM.
성형(shaping.shape): 400 Hz 고역통과(바닥 -20 dB) + 625 Hz 위 -29 dB 선반. 00_git(MP-SENet B_shaped)의 학습 목표와 같은 필터."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model.tfgridnet import TFGridNet  # noqa: E402
from shaping import shape  # noqa: E402

FS = 16000


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = TFGridNet(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="input")
    p.add_argument("--output", default="output")
    p.add_argument("--ckpt", default=str(HERE / "weights" / "Predictor.pt"))
    p.add_argument("--no_shape", action="store_true", help="성형 후처리를 끈다 (모델 출력 그대로)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)
    files = sorted(Path(a.input).glob("*.wav"))  # Path.glob: 경로의 [] 를 패턴으로 읽지 않음
    if not files:
        raise SystemExit(f"{a.input}에 WAV가 없습니다")
    os.makedirs(a.output, exist_ok=True)
    for f in files:
        x, fs = sf.read(f, dtype="float32")
        assert fs == FS and x.ndim == 1, f"16 kHz 모노가 아닙니다: {f}"
        with torch.no_grad():
            y = model(torch.from_numpy(x)[None].to(device), sr=FS)[0].float().cpu().numpy()
        y = y.astype(np.float64)
        if not a.no_shape:
            y = shape(y, use_gate=False)
        y = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
        y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))  # 클리핑 방지
        sf.write(os.path.join(a.output, f.name), y, FS, subtype="PCM_16")
    print(f"{len(files)}개 처리 완료 -> {a.output} (성형 {'끔' if a.no_shape else '켬'})")


if __name__ == "__main__":
    main()
