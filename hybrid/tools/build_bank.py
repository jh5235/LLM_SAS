"""Train-only noise template bank (noise = noisy - clean per training file, stitched per noise code)."""
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
_sys.path.insert(0, str(_P(__file__).resolve().parent))
_sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "training_conformer"))

import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from common import load_split
from nr_ref.refnoise import stitch, save_bank


def _stitch(args):
    code, pieces = args
    return code, stitch(pieces)


if __name__ == "__main__":
    splits = sys.argv[1].split(",") if len(sys.argv) > 1 else ["train"]
    out = sys.argv[2] if len(sys.argv) > 2 else "bank/bank_train.npz"
    groups = defaultdict(list)
    for sp in splits:
        man, W = load_split(sp)
        for i, code in enumerate(man.noise_code.values):
            groups[code].append(W[i, 0].astype(np.float64) - W[i, 1].astype(np.float64))
    t = time.time()
    with Pool(4) as p:
        bank = dict(p.map(_stitch, sorted(groups.items(), key=lambda kv: -len(kv[1]))))
    save_bank(out, bank, max_mb=400)
    tot = sum(len(x) for v in bank.values() for x in v)
    print(f"codes {len(bank)}, islands {sum(len(v) for v in bank.values())}, total {tot/16000/60:.1f} min, {time.time()-t:.0f}s")
