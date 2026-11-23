"""Training data for a DL post-filter of the per-file DSP: NOISEX-noise mixtures -> FINAL per-file DSP output.
Memory-lean: mixtures are written in chunks, each chunk is run through the DSP and collected as float32.
usage: python gen_pf_data.py N_MIX OUT_DIR [jobs] [chunk]
"""
import os, sys, math, shutil, gc
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
import soundfile as sf
from common import load_split

n_mix, out = int(sys.argv[1]), Path(sys.argv[2])
jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 300
man, W = load_split("train")
nx = np.flatnonzero(man.noise_collection.values == "NOISEX-92")
snrs = man.target_snr_db.values[nx].astype(np.float64)
rng = np.random.default_rng(123)
e_c = (W[:, 1].astype(np.float64) ** 2).sum(1)
e_n = ((W[:, 0] - W[:, 1]).astype(np.float64) ** 2).sum(1) + 1e-12
Lw = W.shape[2]
X = np.empty((n_mix, Lw), np.float32); S = np.empty((n_mix, Lw), np.float32); Fo = np.empty((n_mix, Lw), np.float32)
for k in range(n_mix):
    if k < len(nx):
        i = j = nx[k]; g = 1.0; sh = 0
    else:
        i = rng.integers(len(W)); j = nx[rng.integers(len(nx))]
        snr = rng.choice(snrs) + rng.uniform(-2.5, 2.5)
        g = math.sqrt(e_c[i] / (e_n[j] * 10 ** (snr / 10))); sh = rng.integers(0, Lw)
    nz = np.roll(W[j, 0] - W[j, 1], sh)
    x = W[i, 1] + g * nz
    peak = np.abs(x).max(); sc = 0.99 / peak if peak > 0.99 else 1.0
    X[k] = x * sc; S[k] = W[i, 1] * sc
del W; gc.collect()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FINAL"))
from denoise.pipeline import process_folder
for c0 in range(0, n_mix, chunk):
    d_in, d_out = out / "in", out / "dsp"
    shutil.rmtree(d_in, ignore_errors=True); shutil.rmtree(d_out, ignore_errors=True); d_in.mkdir(parents=True)
    ks = range(c0, min(n_mix, c0 + chunk))
    for k in ks:
        sf.write(d_in / f"m{k:05d}.wav", X[k], 16000, subtype="PCM_16")
    for k in ks:
        X[k] = sf.read(d_in / f"m{k:05d}.wav", dtype="float32")[0]      # quantised as the DSP saw it
    process_folder(d_in, d_out, cross_file=False, jobs=jobs, log=lambda *a, **kw: None)
    for k in ks:
        Fo[k] = sf.read(d_out / f"m{k:05d}.wav", dtype="float32")[0]
    print(f"chunk {c0}-{ks[-1]} done", flush=True)
    gc.collect()
shutil.rmtree(out / "in", ignore_errors=True); shutil.rmtree(out / "dsp", ignore_errors=True)
np.savez(out / "pf_data.npz", noisy=X, clean=S, dsp=Fo)
print("saved", out / "pf_data.npz", X.shape, flush=True)
