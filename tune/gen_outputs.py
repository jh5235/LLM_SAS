"""1단계: GAP Predictor 원본 출력(성형 전)을 한 번만 만들어 캐시로 저장합니다.

  python tune/gen_outputs.py --data <split 폴더> --out cache/train.npz [--tta 4]

<split 폴더> 구조: noisy/*_noisy.wav 와 clean/*.wav (과제 train/validation, unseen 세트와 같음).
저장 내용: names, clean, est(모델 출력 1회), est_tta(--tta>1일 때 TTA 평균).
TTA = 앞쪽 0 채움으로 시간을 조금씩 밀기 + 부호 뒤집기를 섞어 여러 번 추론한 뒤 되돌려 평균.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.tfgridnet import TFGridNet  # noqa: E402

FS = 16000
# (앞쪽 지연 표본 수, 부호). 홉 길이의 배수가 아닌 값을 섞어 프레임 경계를 바꿉니다.
TTA_PLAN = [(0, 1), (37, -1), (80, 1), (123, -1), (160, 1), (203, -1), (240, 1), (283, -1)]


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = TFGridNet(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def run(model, xs, device, shift=0, sign=1):
    x = torch.from_numpy(np.stack(xs)).to(device) * sign
    if shift:
        x = torch.nn.functional.pad(x, (shift, 0))
    y = model(x, sr=FS).float() * sign
    n = len(xs[0])
    y = y[:, shift:shift + n]
    if y.shape[1] < n:
        y = torch.nn.functional.pad(y, (0, n - y.shape[1]))
    return y.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default=str(ROOT / "weights" / "Predictor.pt"))
    p.add_argument("--tta", type=int, default=1, help="1이면 TTA 안 함, 최대 8")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="앞에서 N개만 (시험용)")
    a = p.parse_args()

    d = Path(a.data)
    files = sorted((d / "noisy").glob("*.wav"))
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit(f"{d / 'noisy'}에 WAV가 없습니다")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)
    plan = TTA_PLAN[:max(1, min(a.tta, len(TTA_PLAN)))]

    names, cleans, est, est_tta = [], [], [], []
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        xs = []
        for f in chunk:
            x, fs = sf.read(f, dtype="float32")
            assert fs == FS and x.ndim == 1, f
            c, _ = sf.read(d / "clean" / f.name.replace("_noisy", ""), dtype="float32")
            xs.append(x); cleans.append(c[:len(x)]); names.append(f.name)
        # 길이가 다르면 배치 대신 하나씩
        groups = [xs] if len({len(x) for x in xs}) == 1 else [[x] for x in xs]
        for g in groups:
            outs = [run(model, g, device, s, sg) for s, sg in plan]
            est.extend(outs[0])
            if len(plan) > 1:
                est_tta.extend(np.mean(outs, axis=0))
        print(f"\r{min(i + a.batch, len(files))}/{len(files)}", end="", flush=True)
    print()

    obj = dict(names=np.array(names), clean=np.array(cleans, dtype=object),
               est=np.array(est, dtype=object))
    if est_tta:
        obj["est_tta"] = np.array(est_tta, dtype=object)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **obj)
    print(f"저장: {a.out} ({len(names)}개, TTA {len(plan)}회)")


if __name__ == "__main__":
    main()
