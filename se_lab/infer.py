"""Denoise every WAV in an input folder into an output folder (same file names, 16 kHz mono, same length).

usage: python infer.py --model_dir runs/<name> [--weights best.pt] --input input --output output
Several --model_dir values average the models' complex spectra outputs (ensemble).
Only the noisy input and the saved weights are used.
"""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from models import build


def load(model_dir, weights):
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(model_dir) / weights, map_location="cpu"))
    return m.eval()


@torch.no_grad()
def enhance(models, wave):
    x = torch.from_numpy(wave.astype(np.float32))[None]
    outs = [m(x)["wave"][0].numpy() for m in models]
    return np.mean(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", nargs="+", required=True)
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--input", default="input")
    ap.add_argument("--output", default="output")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    models = [load(d, a.weights) for d in a.model_dir]
    src, dst = Path(a.input), Path(a.output)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() == ".wav")
    for k, f in enumerate(files, 1):
        wave, sr = sf.read(f, dtype="float32", always_2d=True)
        info = sf.info(f)
        if sr != 16000:
            raise ValueError(f"{f.name}: expected 16 kHz, got {sr}")
        mono = wave.mean(1)
        y = enhance(models, mono)[: len(mono)]
        if len(y) < len(mono):
            y = np.pad(y, (0, len(mono) - len(y)))
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0.999:
            y = y * (0.999 / peak)
        sf.write(dst / f.name, y, 16000, subtype=info.subtype if info.subtype in ("PCM_16", "PCM_24", "FLOAT") else "PCM_16")
        if k % 50 == 0 or k == len(files):
            print(f"{k}/{len(files)} done", flush=True)


if __name__ == "__main__":
    main()
