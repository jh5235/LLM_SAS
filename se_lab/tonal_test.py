import json, numpy as np, pandas as pd, time, torch
from pathlib import Path
from common import load_split, pesq_batch
from tonal_fit import fit_tones
from models import build
torch.set_num_threads(3)
split = "validation"
man, V = load_split(split)
S = np.load("analysis/stage1b_validation.npz")
nomatch = np.flatnonzero(S["nmatch"] == 0)
F = np.load("analysis/h4_outputs.npz")["F"]
cfg = json.loads(Path("model_speech/config.json").read_text())
m = build(cfg["model"], **json.loads(cfg["kw"])); m.load_state_dict(torch.load("model_speech/weights.pt")); m.eval()
def stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)
def gain(xx, sh, nn):
    X, Sh, Nn = stft(xx), stft(sh), stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)
for i in nomatch:
    x = V[i, 0].astype(np.float64)
    nh, share, fr = fit_tones(x)
    out = ""
    if share > 0:
        c = 1.0
        for _ in range(16):
            with torch.no_grad():
                sh = m(torch.from_numpy((x - c * nh)[None].astype(np.float32)))["wave"][0].numpy().astype(np.float64)
            cn = gain(x, sh, nh); conv = abs(cn - c) < 1e-4 * abs(c); c = cn
            if conv: break
        p0 = pesq_batch(V[i:i+1, 1], (x - nh)[None])[0]; p1 = pesq_batch(V[i:i+1, 1], (x - c * nh)[None])[0]
        out = f"tone-sub {p0:.3f} refined(c={c:.3f}) {p1:.3f}"
    pf = pesq_batch(V[i:i+1, 1], F[i:i+1])[0]
    print(f"{man.segment_id[i]} {man.noise_code[i]:16s} share {share:6.3f} tones {[round(v,2) for v in fr][:4]} F {pf:.3f} {out}", flush=True)
