"""Stage 2: DL-assisted re-matching. The DL speech estimate s_hat is removed first, so the templates are matched
against e = x - s_hat (mostly noise): lags, gains and coverage become far more precise.

usage: python stage2.py --speech runs/<general DL> [--iters 2] [--split validation]
writes analysis/stage2_<split>.npz (y, cov, depth, nmatch, c) and prints validation PESQ.
"""
import argparse, json, os, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # pool workers must be single-threaded; torch gets its threads explicitly
from multiprocessing import get_context
from pathlib import Path
import numpy as np

_BANK = None


def _init(path):
    global _BANK
    os.environ["OMP_NUM_THREADS"] = "1"
    from nr_ref.refnoise import load_bank
    _BANK = load_bank(path)


def _match_one(args):
    """e: noise estimate; x: noisy. Matches are searched in e; each match's lag is refined (+-2) and its gain
    fitted on e; the noise model is subtracted from x."""
    x, e = args
    from matcher import find_matches2
    n = len(x)
    matches = find_matches2(e, _BANK, allow_tonal=False, max_matches=5)
    nh = np.zeros(n); covm = np.zeros(n, bool); depths = []
    for j, lag, start, end, score, ncc, depth, g, free in matches:
        T = _BANK[j][1].astype(np.float64)
        best = None
        for dl in range(-2, 3):
            lg = lag + dl
            s0, e0 = max(0, -lg), min(n, len(T) - lg)
            if e0 - s0 < 1000:
                continue
            fr = ~covm[s0:e0]
            seg = T[s0 + lg:e0 + lg] * fr
            den = np.dot(seg, seg)
            if den <= 0:
                continue
            gg = np.dot(e[s0:e0] * fr, seg) / den
            res = np.sum((e[s0:e0] * fr - gg * seg) ** 2)
            if best is None or res < best[0]:
                best = (res, s0, e0, seg, gg, fr)
        if best is None:
            continue
        _, s0, e0, seg, gg, fr = best
        nh[s0:e0] += gg * seg
        covm[s0:e0] |= fr
        depths.append(depth)
    cov = covm.astype(np.float64)
    if cov.any() and not cov.all():
        k = np.hanning(321); k /= k.sum()
        cov = np.convolve(cov, k, mode="same")
    return nh.astype(np.float32), cov.astype(np.float32), (max(depths) if depths else np.nan), len(depths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", required=True)
    ap.add_argument("--which", default="best.pt")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--bank", default="bank/bank_train.npz")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import torch
    from common import load_split, pesq_batch
    from models import build
    torch.set_num_threads(3)
    man, W = load_split(a.split)
    x = W[:, 0].astype(np.float64)
    S1 = np.load(f"analysis/stage1b_{a.split}.npz")
    y = S1["y1"].astype(np.float64)
    cfg = json.loads((Path(a.speech) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(a.speech) / a.which, map_location="cpu")); m.eval()

    def dl(X):
        with torch.no_grad():
            return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(X[k:k + 16], np.float32)))["wave"].numpy()
                                   for k in range(0, len(X), 16)]).astype(np.float64)

    pool = get_context("fork").Pool(a.procs, initializer=_init, initargs=(a.bank,))
    for it in range(a.iters):
        t = time.time()
        sh = dl(y)
        res = pool.map(_match_one, list(zip(x, x - sh)), chunksize=1)
        nh, cov, depth, nm = (np.array(v) for v in zip(*res))
        y = x - nh.astype(np.float64)
        print(f"iter {it + 1}: {time.time() - t:.0f}s, matched {np.mean(nm > 0):.2f}, coverage {cov.mean():.3f}", flush=True)
    pool.close()
    np.savez(f"analysis/stage2_{a.split}{a.tag}.npz", y=y.astype(np.float32), cov=cov, depth=depth, nmatch=nm, nh=nh)
    if a.split == "validation":
        import pandas as pd
        s = W[:, 1].astype(np.float64)
        ref = S1["ref"].astype(np.float64)
        has = nm > 0
        combo = np.where(has[:, None], cov * y + (1 - cov) * ref, ref)   # ch1 DSP output where not covered
        r = man[["noise_collection"]].copy()
        r["stage2 y"] = pesq_batch(s, y); r["stage2 + ch1 fallback"] = pesq_batch(s, combo)
        print(r.drop(columns="noise_collection").mean().round(4).to_string())
        print(r.groupby("noise_collection").mean().round(3).to_string())


if __name__ == "__main__":
    main()
