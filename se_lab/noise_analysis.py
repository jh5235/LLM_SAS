"""Per-noise-code profile of the train/validation noise (noise = noisy - clean).

Columns: counts, level, spectral centroid / flatness / low-band share, non-stationarity (std of frame energy),
and 'repeat': the best normalised cross-correlation between noise segments of two different files of the same
code (close to 1 = the same recording segment re-used, i.e. a short clip that keeps coming back).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.signal import stft
from common import load_split

rng = np.random.default_rng(0)
rows = []
man_t, W_t = load_split("train")
man_v, W_v = load_split("validation")
noise_t = W_t[:, 0] - W_t[:, 1]
noise_v = W_v[:, 0] - W_v[:, 1]


def profile(n):
    f, t, Z = stft(n, 16000, nperseg=512, noverlap=384)
    P = np.abs(Z) ** 2 + 1e-12
    spec = P.mean(1)
    centroid = float((f * spec).sum() / spec.sum())
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    low = float(spec[f < 500].sum() / spec.sum())
    fe = 10 * np.log10(P.sum(0))
    return centroid, flat, low, float(np.std(fe)), float(np.percentile(fe, 95) - np.percentile(fe, 5))


def best_ncc(a, b):
    """max normalised cross-correlation over all lags (FFT), on whitened-ish (pre-emphasised) signals."""
    a = np.append(a[0], a[1:] - 0.95 * a[:-1]); b = np.append(b[0], b[1:] - 0.95 * b[:-1])
    n = len(a) + len(b)
    nf = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(a, nf) * np.conj(np.fft.rfft(b, nf)), nf)
    return float(np.max(np.abs(c)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


for code, g in man_t.groupby("noise_code"):
    idx = g.index.values
    prof = np.array([profile(noise_t[i]) for i in idx[:12]])
    lvl = 10 * np.log10(np.mean(noise_t[idx] ** 2, axis=1) + 1e-12)
    rep = []
    if len(idx) >= 2:
        for _ in range(min(6, len(idx) * (len(idx) - 1) // 2)):
            i, j = rng.choice(idx, 2, replace=False)
            rep.append(best_ncc(noise_t[i], noise_t[j]))
    vi = man_v.index[man_v.noise_code == code].values
    vrep = [max(best_ncc(noise_v[k], noise_t[i]) for i in rng.choice(idx, min(6, len(idx)), replace=False)) for k in vi[:3]]
    rows.append(dict(code=code, collection=g.noise_collection.iloc[0], category=g.noise_category.iloc[0],
                     n_train=len(idx), n_val=len(vi), level_db=round(float(np.mean(lvl)), 1),
                     centroid_hz=round(float(prof[:, 0].mean())), flatness=round(float(prof[:, 1].mean()), 3),
                     low500_share=round(float(prof[:, 2].mean()), 2), energy_std_db=round(float(prof[:, 3].mean()), 1),
                     energy_range_db=round(float(prof[:, 4].mean()), 1),
                     repeat_train=round(float(np.max(rep)), 2) if rep else np.nan,
                     repeat_val_vs_train=round(float(np.max(vrep)), 2) if vrep else np.nan))

df = pd.DataFrame(rows).sort_values(["collection", "category", "code"])
os.makedirs("analysis", exist_ok=True)
df.to_csv("analysis/noise_types.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(df.to_string(index=False))
print("\nby category:")
print(df.groupby("category").agg(codes=("code", "count"), n_train=("n_train", "sum"), n_val=("n_val", "sum"),
                                  centroid=("centroid_hz", "mean"), flat=("flatness", "mean"),
                                  estd=("energy_std_db", "mean"), rep=("repeat_train", "mean"),
                                  rep_val=("repeat_val_vs_train", "mean")).round(2).sort_values("estd").to_string())
