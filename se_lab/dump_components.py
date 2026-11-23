"""Per-file components of the hybrid pipeline for offline routing studies (validation, train-only bank).

Saves analysis/components_val.npz: x, F (FINAL per-file DSP), C (challenge-1 DSP of x), yg (gain-refined template
output), base (DSP fill for partial coverage), dsp_yg (challenge-1 DSP of yg), cov, depth, nmatch, noisex flag.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import soundfile as sf

PKG = Path(__file__).resolve().parents[1] / "submission_hybrid"
sys.path.insert(0, str(PKG))
import enhance as E                           # package code (matcher, gain refinement, load_net)

_B = None


def _init(path):
    global _B
    from nr_ref.refnoise import load_bank
    _B = load_bank(path)
    E._BANK = _B


def _work(x):
    from nr_ref.pipeline import enhance_signal
    res = E._stage1(x)
    C = enhance_signal(x.astype(np.float64))
    return res, C


if __name__ == "__main__":
    import torch
    from common import ROOT
    import pandas as pd
    man = pd.read_csv(ROOT / "validation" / "samples.csv")
    names = [Path(p).name for p in man.noisy_path]
    X = np.stack([sf.read(ROOT / p, dtype="float64")[0] for p in man.noisy_path])
    Fdir = Path("analysis/final_ind_val")
    F = np.stack([sf.read(Fdir / n, dtype="float64")[0] for n in names])
    with get_context("fork").Pool(4, initializer=_init, initargs=("bank/bank_train.npz",)) as p:
        out = p.map(_work, list(X), chunksize=1)
    torch.set_num_threads(4)
    net = E.load_net()

    def speech(z):
        with torch.no_grad():
            return net(torch.from_numpy(np.asarray(z, np.float32)[None]))["wave"][0].numpy().astype(np.float64)

    from nr_ref.pipeline import enhance_signal
    n = len(X)
    yg = X.copy(); base = np.zeros_like(X); dsp_yg = np.zeros_like(X); C = np.zeros_like(X)
    cov = np.zeros_like(X); depth = np.full(n, np.nan); nm = np.zeros(n, int); noisex = np.zeros(n, bool); hasbase = np.zeros(n, bool)
    for i, ((res, c), x) in enumerate(zip(out, X)):
        C[i] = c
        if res is None:
            continue
        y1, cv, dp, k, b, nxf, matches = res
        cov[i], depth[i], nm[i], noisex[i] = cv, dp, k, nxf
        if k == 0:
            continue
        nh = x - y1
        mk = (cv > 0.5).astype(np.float64)
        cc = 1.0
        if mk.sum() >= 1600:
            for _ in range(16):
                sh = speech(x - cc * nh)
                cn = E._gain_stft(x * mk, sh * mk, nh * mk)
                conv = abs(cn - cc) < 1e-4 * max(abs(cc), 1e-6)
                cc = cn
                if conv:
                    break
        yg[i] = x - cc * nh
        if b is not None:
            base[i] = b; hasbase[i] = True
        if dp > E.DSP_ABOVE:
            dsp_yg[i] = enhance_signal(yg[i])
    np.savez("analysis/components_val.npz", X=X, F=F, C=C, yg=yg, base=base, hasbase=hasbase, dsp_yg=dsp_yg,
             cov=cov, depth=depth, nmatch=nm, noisex=noisex)
    print("saved components", n)
