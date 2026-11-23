"""Blind correction of the template-subtraction gain with a DL speech estimate (validation study).

x = s + a*T. Stage 1 subtracts g0*T (nh = x - y1). The LS gain is biased by the speech/template cross term,
so the speech is first estimated by the DL model and removed: c = <x - s_hat, nh> / <nh, nh> (optionally in a
speech-weighted STFT form), iterated; output y = x - c*nh inside the covered region.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--which", default="best.pt")
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])
S1 = np.load("analysis/stage1_validation.npz")
y1, cov, ref, nm = S1["y1"].astype(np.float64), S1["cov"].astype(np.float64), S1["ref"].astype(np.float64), S1["nmatch"]
x, s = V[:, 0].astype(np.float64), V[:, 1].astype(np.float64)
nh = x - y1
cfg = json.loads((Path(a.run) / "config.json").read_text())
m = build(cfg["model"], **json.loads(cfg["kw"]))
m.load_state_dict(torch.load(Path(a.run) / a.which, map_location="cpu")); m.eval()


@torch.no_grad()
def dl(X):
    return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(X[k:k + 16], np.float32)))["wave"].numpy()
                           for k in range(0, len(X), 16)]).astype(np.float64)


def stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def gain_time(xx, sh, nn, mask):
    num = np.sum(((xx - sh) * nn)[mask]); den = np.sum((nn * nn)[mask]) + 1e-20
    return num / den


def gain_stft(xx, sh, nn, p=1.0):
    X, Sh, Nn = stft(xx), stft(sh), stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12) ** p
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


has = (nm > 0) & (np.sum(nh ** 2, 1) > 0)
results = {"ref(ch1)": ref}
true_c = np.array([np.dot(nh[i], x[i] - s[i]) / np.dot(nh[i], nh[i]) if has[i] else 1.0 for i in range(len(x))])
for method in ["time", "stft"]:
    c = np.ones(len(x))
    for it in range(a.iters):
        y = x - c[:, None] * nh
        sh = dl(y)
        for i in np.flatnonzero(has):
            mk = cov[i] > 0.5
            if mk.sum() < 1600:
                continue
            c[i] = gain_time(x[i], sh[i], nh[i], mk) if method == "time" else gain_stft(x[i] * mk, sh[i] * mk, nh[i] * mk)
        err = np.median(np.abs(c[has] - true_c[has]) / np.abs(true_c[has]))
        y = x - c[:, None] * nh
        out = np.where(has[:, None], cov * y + (1 - cov) * ref, ref)
        results[f"{method} it{it + 1}"] = out
        print(f"{method} iter {it + 1}: median rel. gain error {err:.4f} (stage-1 gain: {np.median(np.abs(1 - true_c[has]) / np.abs(true_c[has])):.4f})", flush=True)
r = man[["noise_collection"]].copy()
for k, v in results.items():
    r[k] = pesq_batch(s, v)
print(r.drop(columns="noise_collection").mean().round(4).to_string())
print(r.groupby("noise_collection").mean().round(3).T.to_string())
np.save("analysis/gain_c_" + Path(a.run).name + ".npy", c)
