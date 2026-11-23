"""Shared helpers for the challenge-2 experiments (data cache, PESQ, STFT)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent / "deep_learning_noise_reduction_challenge"
CACHE = Path(os.environ.get("SE_CACHE", "/root/se_cache"))
SR = 16000


def load_split(split):
    """Returns (manifest, waves[N, 2, L]) with waves[:,0]=noisy, waves[:,1]=clean (float32)."""
    man = pd.read_csv(ROOT / split / "samples.csv")
    cache = CACHE / f"{split}.npy"
    if cache.is_file():
        w = np.load(cache)
        if w.shape[0] == len(man):
            return man, w
    w = np.empty((len(man), 2, int(man.num_samples.iloc[0])), np.float32)
    for i, r in enumerate(man.itertuples()):
        w[i, 0] = sf.read(ROOT / r.noisy_path, dtype="float32")[0]
        w[i, 1] = sf.read(ROOT / r.clean_path, dtype="float32")[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, w)
    return man, w


def _pesq_one(args):
    from pesq import pesq
    ref, deg = args
    try:
        return float(pesq(SR, ref.astype(np.float64), deg.astype(np.float64), "wb"))
    except Exception:
        return float("nan")


_POOL = None


def pesq_batch(refs, degs, procs=8):
    """Mean-able list of PESQ-WB scores, computed in a process pool."""
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        _POOL = mp.get_context("fork").Pool(procs)
    return _POOL.map(_pesq_one, list(zip(refs, degs)), chunksize=4)
