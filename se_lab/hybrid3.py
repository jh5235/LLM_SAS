"""Final-combination study on validation, from a stage-2 result:
covered part = stage-2 template cancellation (optionally polished by the STFT-weighted gain refinement),
uncovered part / unmatched files = one of: ch1 DSP output, DL general, DL NOISEX specialist.

Routing must not use labels: a file is 'noisex-like' when it has no match at all or its matches come from
NOISEX islands (the island's code is known from the bank).
usage: python hybrid3.py --stage2 analysis/stage2_validation_a.npz --speech runs/r1 --dl runs/r1 runs/r3
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("--stage2", required=True)
ap.add_argument("--speech", required=True)
ap.add_argument("--dl", nargs="*", default=[])
ap.add_argument("--which", default="best.pt")
ap.add_argument("--polish", type=int, default=2, help="STFT-weighted gain refinement iterations on stage-2 output")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_num_threads(4)
man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])
x, s = V[:, 0].astype(np.float64), V[:, 1].astype(np.float64)
S1 = np.load("analysis/stage1b_validation.npz")
ref, dsp = S1["ref"].astype(np.float64), S1["dsp"].astype(np.float64)
S2 = np.load(a.stage2)
y2, cov, nm, nh = S2["y"].astype(np.float64), S2["cov"].astype(np.float64), S2["nmatch"], S2["nh"].astype(np.float64)
has = nm > 0


def load(run):
    cfg = json.loads((Path(run) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(run) / a.which, map_location="cpu"))
    return m.eval()


@torch.no_grad()
def run_dl(m, X):
    return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(X[k:k + 16], np.float32)))["wave"].numpy()
                           for k in range(0, len(X), 16)]).astype(np.float64)


def stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def gain_stft(xx, sh, nn):
    X, Sh, Nn = stft(xx), stft(sh), stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


ms = load(a.speech)
c = np.ones(len(x))
for it in range(a.polish):
    sh = run_dl(ms, x - c[:, None] * nh)
    for i in np.flatnonzero(has):
        mk = (cov[i] > 0.5).astype(np.float64)
        if mk.sum() >= 1600:
            c[i] = gain_stft(x[i] * mk, sh[i] * mk, nh[i] * mk)
yc = x - c[:, None] * nh

fill = {"ch1": ref, "dsp": dsp}
for run in a.dl:
    fill[Path(run).name] = run_dl(load(run), x)
variants = {}
for name, U in fill.items():
    variants[f"stage2 + {name}"] = np.where(has[:, None], cov * y2 + (1 - cov) * U, U)
    variants[f"stage2 polished + {name}"] = np.where(has[:, None], cov * yc + (1 - cov) * U, U)
r = man[["segment_id", "noise_collection", "noise_category", "noise_code"]].copy()
for k, v in variants.items():
    r[k] = pesq_batch(s, v)
cols = list(variants)
pd.set_option("display.width", 250)
print(r[cols].mean().round(4).to_string())
print(r.groupby("noise_collection")[cols].mean().round(3).T.to_string())
r.to_csv(f"analysis/hybrid3{a.tag}.csv", index=False, encoding="utf-8-sig")
nx = r[r.noise_collection == "NOISEX-92"]
print(nx.groupby("noise_code")[cols].mean().round(2).T.to_string())
