import json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
from common import load_split, pesq_batch
from models import build
torch.set_num_threads(3)
man, V = load_split("validation")
S = np.load("analysis/stage1b_validation.npz")
x, s = V[:, 0].astype(np.float64), V[:, 1].astype(np.float64)
y1, cov = S["y1"].astype(np.float64), S["cov"].astype(np.float64)
nh = x - y1; nt = x - s
r = pd.read_csv("analysis/hybrid4.csv"); full = r["full"].values
idx = np.flatnonzero(full)
true = np.array([np.dot(nh[i], nt[i]) / np.dot(nh[i], nh[i]) for i in idx])
run = sys.argv[1] if len(sys.argv) > 1 else "model_speech"
cfg = json.loads((Path(run) / "config.json").read_text())
m = build(cfg["model"], **json.loads(cfg["kw"]))
w = "weights.pt" if (Path(run) / "weights.pt").exists() else "best.pt"
m.load_state_dict(torch.load(Path(run) / w)); m.eval()
def dl(X):
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(X[k:k+16].astype(np.float32)))["wave"].numpy() for k in range(0, len(X), 16)]).astype(np.float64)
def stft(z, n=512, h=128):
    win = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * win
    return np.fft.rfft(fr, axis=-1)
def gain(xx, sh, nn, p=1.0, eps=1e-3):
    X, Sh, Nn = stft(xx), stft(sh), stft(nn)
    wt = 1.0 / (np.abs(Sh) ** 2 + eps * np.mean(np.abs(Nn) ** 2) + 1e-12) ** p
    return np.sum(wt * np.real((X - Sh) * np.conj(Nn))) / (np.sum(wt * np.abs(Nn) ** 2) + 1e-20)
for name, iters, p, eps in [("it12 p1", 12, 1, 1e-3), ("it16 p1", 16, 1, 1e-3)]:
    c = np.ones(len(idx))
    for it in range(iters):
        sh = dl(x[idx] - c[:, None] * nh[idx])
        for k, i in enumerate(idx):
            mk = (cov[i] > 0.5).astype(np.float64)
            c[k] = gain(x[i] * mk, sh[k] * mk, nh[i] * mk, p, eps)
    y = x[idx] - c[:, None] * nh[idx]
    sc = np.array(pesq_batch(s[idx], y))
    print(f"{name:18s} PESQ {sc.mean():.4f}  median rel gain err {np.median(np.abs(c - true) / true):.4f}", flush=True)
