"""Hybrid on validation: improved template cancellation (stage1b) + DL gain refinement + DL/DSP for the rest.

usage: python hybrid2.py --speech runs/<general> [--uncov runs/<specialist>] [--iters 4]
"""
import argparse, json, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("--speech", required=True, help="DL run used as speech estimator for the gain refinement")
ap.add_argument("--uncov", nargs="*", default=[], help="DL runs tried for the uncovered parts")
ap.add_argument("--which", default="best.pt")
ap.add_argument("--iters", type=int, default=4)
ap.add_argument("--stage", default="analysis/stage1b_validation.npz")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_num_threads(a.threads)
man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])
S = np.load(a.stage)
y1, cov, ref, dsp, nm, depth = (S[k].astype(np.float64) if S[k].dtype.kind == "f" else S[k]
                                for k in ("y1", "cov", "ref", "dsp", "nmatch", "depth"))
x, s = V[:, 0].astype(np.float64), V[:, 1].astype(np.float64)
nh = x - y1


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
has = (nm > 0) & (np.sum(nh ** 2, 1) > 0)
c = np.ones(len(x))
for it in range(a.iters):
    sh = run_dl(ms, x - c[:, None] * nh)
    for i in np.flatnonzero(has):
        mk = (cov[i] > 0.5).astype(np.float64)
        if mk.sum() >= 1600:
            c[i] = gain_stft(x[i] * mk, sh[i] * mk, nh[i] * mk)
yg = x - c[:, None] * nh

# the challenge-1 logic output, with the refined gain on the covered part
full = has & (cov.mean(1) >= 0.98) & (np.nan_to_num(depth, nan=1.0) <= 0.13)
approx = has & (np.nan_to_num(depth, nan=0.0) > 0.13)
G1 = ref + cov * (yg - y1)
G1[full] = yg[full]
if approx.any():
    from nr_ref.pipeline import enhance_signal
    for i in np.flatnonzero(approx):
        G1[i] = enhance_signal(yg[i])
variants = {"ref_new(ch1 logic)": ref, "G1 gain-refined": G1}
for run in a.uncov:
    mu = load(run)
    U = run_dl(mu, x)
    name = Path(run).name
    out = np.where(has[:, None], cov * yg + (1 - cov) * U, U)
    variants[f"G2 cov*yg+(1-cov)*DL[{name}]"] = out
    # DL only where nothing matched, ch1/DSP logic elsewhere
    variants[f"G3 G1 but DL[{name}] if no match"] = np.where(has[:, None], G1, U)
    # DL replaces the DSP only for the uncovered part of partially covered files
    out4 = G1.copy()
    part = has & ~full & ~approx
    out4[part] = (cov * yg + (1 - cov) * U)[part]
    out4[~has] = U[~has]
    variants[f"G4 DL[{name}] for uncovered+nomatch"] = out4
r = man[["segment_id", "noise_collection", "noise_category"]].copy()
for k, v in variants.items():
    r[k] = pesq_batch(s, v)
cols = list(variants)
pd.set_option("display.width", 250)
print(r[cols].mean().round(4).to_string())
print(r.groupby("noise_collection")[cols].mean().round(3).T.to_string())
r.to_csv(f"analysis/hybrid2{a.tag}.csv", index=False, encoding="utf-8-sig")
np.save(f"analysis/hybrid2_c{a.tag}.npy", c)
