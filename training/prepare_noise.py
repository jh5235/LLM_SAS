"""잡음 원본(NOISEX-92, Nonspeech)을 학습용/평가용으로 나누고, 처음 보는 잡음 평가셋을 만든다.

  python prepare_noise.py <speechdnn/Noises 폴더>

출력
  data/external/noise_known/    학습용 (과제 88종 + 과제에 안 쓰인 원본 중 평가용이 아닌 것)
  data/external/noise_holdout/  평가 전용 (학습에 넣지 않는다)
  data/external/unseen/         과제 validation의 clean + holdout 잡음, 164쌍 (seed 고정)
"""
import csv
import os
import shutil
import sys

import numpy as np
import soundfile as sf
import soxr

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = f"{HERE}/data/external"
HOLDOUT = {"babble", "n3", "n7", "n11", "n15", "n85", "n91"}  # 과제에 쓰이지 않은 원본 중 평가 전용


def main(repo):
    for d in ("noise_known", "noise_holdout", "unseen/clean", "unseen/noisy"):
        os.makedirs(f"{EXT}/{d}", exist_ok=True)
    count = {"noise_known": 0, "noise_holdout": 0}
    for sub in ("NoiseX-92", "Nonspeech"):
        for name in sorted(os.listdir(f"{repo}/{sub}")):
            if not name.lower().endswith(".wav"):
                continue
            dst = "noise_holdout" if name[:-4].lower() in HOLDOUT else "noise_known"
            shutil.copy(f"{repo}/{sub}/{name}", f"{EXT}/{dst}/{name}")
            count[dst] += 1
    print(count)
    assert count == {"noise_known": 108, "noise_holdout": 7}, "원본 파일 구성이 예상(115개)과 다릅니다"

    val = f"{HERE}/data/challenge"
    noises = []
    for name in sorted(os.listdir(f"{EXT}/noise_holdout")):
        x, fs = sf.read(f"{EXT}/noise_holdout/{name}", dtype="float64", always_2d=True)
        noises.append((name[:-4], soxr.resample(x[:, 0], fs, 16000)))
    with open(f"{val}/validation/samples.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(0)
    out = []
    for i, row in enumerate(rows):
        s, _ = sf.read(f"{val}/{row['clean_path']}", dtype="float64")
        code, n = noises[i % len(noises)]
        n = np.tile(n, int(np.ceil(2 * len(s) / len(n))))
        start = rng.integers(0, len(n) - len(s) + 1)
        d = n[start:start + len(s)]
        snr = float(rng.choice([0, 5, 10, 15]))
        y = s + d * np.sqrt((s ** 2).mean() / ((d ** 2).mean() * 10 ** (snr / 10) + 1e-12))
        scale = min(1.0, 0.98 / np.abs(y).max())
        seg = row["segment_id"]
        sf.write(f"{EXT}/unseen/clean/{seg}.wav", s * scale, 16000, subtype="PCM_16")
        sf.write(f"{EXT}/unseen/noisy/{seg}_noisy.wav", y * scale, 16000, subtype="PCM_16")
        out.append({"segment_id": seg, "clean_path": f"unseen/clean/{seg}.wav",
                    "noisy_path": f"unseen/noisy/{seg}_noisy.wav", "noise_category": code, "target_snr_db": snr})
    with open(f"{EXT}/unseen/samples.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader()
        w.writerows(out)
    print(f"처음 보는 잡음 평가셋 {len(out)}쌍 -> {EXT}/unseen")


if __name__ == "__main__":
    main(sys.argv[1])
