"""Stage 1 of the hybrid: matched noise-template cancellation with the TRAIN-ONLY bank, for a split.

Saves analysis/stage1_<split>.npz with y1 (template-cancelled), cov (per-sample coverage), depth (worst
cancellation depth of the accepted matches, nan if none), nmatch, and the challenge-1 reference pipeline
output (template + DSP fallback) for comparison.
usage: python stage1.py validation [bank/bank_train.npz] [procs]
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
    from nr_ref.refnoise import cancel_reference
    from nr_ref.pipeline import enhance_signal_ref
    x = x.astype(np.float64)
    y1, cov, matches = cancel_reference(x, _BANK)
    depth = max(m[6] for m in matches) if matches else np.nan
    ref = enhance_signal_ref(x, bank=_BANK)
    return y1.astype(np.float32), cov.astype(np.float32), depth, len(matches), ref.astype(np.float32)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "validation"
    bank = sys.argv[2] if len(sys.argv) > 2 else "bank/bank_train.npz"
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    man, W = load_split(split)
    t = time.time()
    with Pool(procs, initializer=_init, initargs=(bank,)) as p:
        res = p.map(_one, list(W[:, 0]), chunksize=2)
    y1, cov, depth, nm, ref = (np.array(v) for v in zip(*res))
    os.makedirs("analysis", exist_ok=True)
    np.savez(f"analysis/stage1_{split}.npz", y1=y1, cov=cov, depth=depth, nmatch=nm, ref=ref)
    print(f"{split}: {len(W)} files in {time.time() - t:.0f}s; matched {np.mean(nm > 0):.2f}, "
          f"mean coverage {cov.mean():.3f}")
    if split == "validation":
        from common import pesq_batch
        print("challenge-1 ref pipeline (train bank) PESQ:", np.nanmean(pesq_batch(W[:, 1], ref)))
        print("template cancellation only (y1) PESQ:", np.nanmean(pesq_batch(W[:, 1], y1)))
