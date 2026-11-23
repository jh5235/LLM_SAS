"""Stage 1 with the improved matcher (matcher.cancel2) + the challenge-1 combination logic.
Saves analysis/stage1b_<split>.npz: y1, cov, depth, nmatch, gains, ref (ch1 logic with the new matcher), dsp (DSP only).
usage: python stage1b.py validation [bank] [procs]
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
from multiprocessing import Pool
import numpy as np
from common import load_split

_BANK = None


def _init(path):
    global _BANK
    from nr_ref.refnoise import load_bank
    _BANK = load_bank(path)


def _one(x):
    from matcher import cancel2
    from nr_ref.pipeline import enhance_signal, REF
    x = x.astype(np.float64)
    y1, cov, matches = cancel2(x, _BANK, allow_tonal=False)
    dsp = enhance_signal(x)
    if not matches:
        ref, depth = dsp, np.nan
    else:
        depth = max(m[6] for m in matches)
        if depth > REF["dsp_above"]:
            ref = enhance_signal(y1)
        elif cov.mean() >= REF["full_thr"]:
            ref = y1
        else:
            nref = dict(REF["noise_prior"], wave=x - y1, mask=cov > 0.999)
            ref = cov * y1 + (1 - cov) * enhance_signal(x, noise_ref=nref)
    return y1.astype(np.float32), cov.astype(np.float32), depth, len(matches), ref.astype(np.float32), dsp.astype(np.float32)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "validation"
    bank = sys.argv[2] if len(sys.argv) > 2 else "bank/bank_train.npz"
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    man, W = load_split(split)
    t = time.time()
    with Pool(procs, initializer=_init, initargs=(bank,)) as p:
        res = p.map(_one, list(W[:, 0]), chunksize=1)
    y1, cov, depth, nm, ref, dsp = (np.array(v) for v in zip(*res))
    np.savez(f"analysis/stage1b_{split}.npz", y1=y1, cov=cov, depth=depth, nmatch=nm, ref=ref, dsp=dsp)
    print(f"{split}: {len(W)} files in {time.time() - t:.0f}s; matched {np.mean(nm > 0):.2f}, mean coverage {cov.mean():.3f}")
    if split == "validation":
        from common import pesq_batch
        import pandas as pd
        r = man[["noise_collection"]].copy()
        r["ref_new"] = pesq_batch(W[:, 1], ref); r["y1_new"] = pesq_batch(W[:, 1], y1); r["dsp"] = pesq_batch(W[:, 1], dsp)
        print(r.drop(columns="noise_collection").mean().round(4).to_string())
        print(r.groupby("noise_collection").mean().round(3).to_string())
