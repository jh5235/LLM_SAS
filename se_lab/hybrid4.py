"""Combination study with the challenge-1 per-file DSP (FINAL --independent) as the filler for NOISEX-like parts.

usage: python hybrid4.py --speech runs/r1_fconf_ph [--final analysis/final_ind_val]
Saves analysis/h4_outputs.npz (yg, c, F) so later studies need no recomputation.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("--speech", required=True)
ap.add_argument("--which", default="best.pt")
ap.add_argument("--final", default="analysis/final_ind_val")
ap.add_argument("--iters", type=int, default=4)
ap.add_argument("--reuse", action="store_true", help="reuse analysis/h4_outputs.npz")
a = ap.parse_args()
torch.set_num_threads(4)
man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])
x, s = V[:, 0].astype(np.float64), V[:, 1].astype(np.float64)
S1 = np.load("analysis/stage1b_validation.npz")
y1, cov, ref, dsp, nm, depth = (S1[k] for k in ("y1", "cov", "ref", "dsp", "nmatch", "depth"))
y1, cov, ref, dsp = (v.astype(np.float64) for v in (y1, cov, ref, dsp))
nh = x - y1
has = (nm > 0) & (np.sum(nh ** 2, 1) > 0)


def stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def gain_stft(xx, sh, nn):
    X, Sh, Nn = stft(xx), stft(sh), stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


if a.reuse and Path("analysis/h4_outputs.npz").is_file():
    z = np.load("analysis/h4_outputs.npz"); yg, c, F = z["yg"], z["c"], z["F"]
else:
    cfg = json.loads((Path(a.speech) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(a.speech) / a.which, map_location="cpu")); m.eval()

    @torch.no_grad()
    def dl(X):
        return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(X[k:k + 16], np.float32)))["wave"].numpy()
                               for k in range(0, len(X), 16)]).astype(np.float64)

    c = np.ones(len(x))
    for it in range(a.iters):
        sh = dl(x - c[:, None] * nh)
        for i in np.flatnonzero(has):
            mk = (cov[i] > 0.5).astype(np.float64)
            if mk.sum() >= 1600:
                c[i] = gain_stft(x[i] * mk, sh[i] * mk, nh[i] * mk)
    yg = x - c[:, None] * nh
    F = np.stack([sf.read(Path(a.final) / Path(p).name, dtype="float64")[0] for p in man.noisy_path])
    np.savez("analysis/h4_outputs.npz", yg=yg, c=c, F=F)

full = has & (cov.mean(1) >= 0.98) & (np.nan_to_num(depth, nan=1.0) <= 0.13)
approx = has & (np.nan_to_num(depth, nan=0.0) > 0.13)
part = has & ~full & ~approx
G1 = ref + cov * (yg - y1)
G1[full] = yg[full]
if approx.any():
    from nr_ref.pipeline import enhance_signal
    for i in np.flatnonzero(approx):
        G1[i] = enhance_signal(yg[i])
nx = man.noise_collection.values == "NOISEX-92"
V_ = {"G1": G1, "F (FINAL per-file)": F}
G6 = G1.copy(); G6[part] = (cov * yg + (1 - cov) * F)[part]; G6[~has] = F[~has]
V_["G6 uncovered+nomatch->F"] = G6
G7 = G6.copy(); G7[approx] = F[approx]
V_["G7 G6 + approx->F"] = G7
G8 = G1.copy(); G8[nx] = F[nx]
V_["oracle-route: NOISEX->F"] = G8
G9 = G1.copy(); G9[nx] = np.where(full[nx, None], yg[nx], (cov * yg + (1 - cov) * F)[nx])
V_["oracle-route: NOISEX->cov*yg+(1-cov)*F"] = G9
r = man[["segment_id", "noise_collection", "noise_code"]].copy()
for k, v in V_.items():
    r[k] = pesq_batch(s, v)
cols = list(V_)
pd.set_option("display.width", 250)
print(r[cols].mean().round(4).to_string())
print(r.groupby("noise_collection")[cols].mean().round(3).T.to_string())
print(r[nx].groupby("noise_code")[cols].mean().round(2).T.to_string())
r["full"], r["approx"], r["part"], r["has"] = full, approx, part, has
r.to_csv("analysis/hybrid4.csv", index=False, encoding="utf-8-sig")
