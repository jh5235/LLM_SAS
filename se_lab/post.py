"""Post-processing candidates evaluated on validation outputs of a trained checkpoint.

PCS = Perceptual Contrast Stretching (Chiang et al., Interspeech 2022), applied the way SEMamba applies it:
log1p magnitude of a 400-point Hamming STFT is multiplied by a band-importance exponent, then expm1 back.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.signal import get_window
from common import load_split, pesq_batch
from models import build


def pcs_table(n_fft=400, sr=16000, strength=1.0):
    g = np.ones(n_fft // 2 + 1)
    g[3:5] = 1.070175439; g[5:8] = 1.182456140; g[8:10] = 1.287719298; g[10:110] = 1.4
    g[110:130] = 1.322807018; g[130:160] = 1.238596491; g[160:190] = 1.161403509; g[190:202] = 1.077192982
    return 1.0 + strength * (g - 1.0)


def pcs(wave, strength=1.0, level=1.0):
    """wave [B, L] numpy -> [B, L]; level rescales the input before the log1p (PCS is level dependent)."""
    x = torch.from_numpy(np.asarray(wave, np.float32)) * level
    win = torch.from_numpy(get_window("hamming", 400).astype(np.float32))
    X = torch.stft(x, 400, 100, window=win, return_complex=True)
    g = torch.from_numpy(pcs_table(strength=strength).astype(np.float32))[None, :, None]
    mag = torch.expm1(g * torch.log1p(X.abs()))
    y = torch.istft(torch.polar(mag, X.angle()), 400, 100, window=win, length=x.shape[-1])
    return (y / level).numpy()


def run_model(run_dir, which="best.pt", V=None):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(run_dir) / which, map_location="cpu"))
    m.eval()
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(V[k:k + 16, 0]))["wave"].numpy() for k in range(0, len(V), 16)])


if __name__ == "__main__":
    torch.set_num_threads(4)
    _, V = load_split("validation")
    pesq_batch(V[:2, 1], V[:2, 0])
    for run in sys.argv[1:]:
        est = run_model(run, V=V)
        base = np.nanmean(pesq_batch(V[:, 1], est))
        print(f"{run}: base {base:.4f}", flush=True)
        for level in [1.0, 4.0, 16.0]:
            for s in [0.5, 1.0, 1.5]:
                sc = np.nanmean(pesq_batch(V[:, 1], pcs(est, s, level)))
                print(f"   PCS strength {s:3.1f} level x{level:4.1f}: {sc:.4f} ({sc - base:+.4f})", flush=True)
