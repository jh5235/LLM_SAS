import json, os, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
ENS = ROOT / "08_ens"
sys.path.insert(0, str(ENS))
from tune.shape2 import shape  # noqa: E402
PARAMS = json.load(open(ENS / "tune/best_params.json"))["params"]
FS = 16000

def load(split):
    m = np.load(ENS / "cache" / split / "meta.npz")
    d = dict(X=m["x"].astype(np.float32), C=m["clean"].astype(np.float32), names=m["names"],
             noise=m["noise"], spk=m["speaker"],
             pred=np.load(ENS / "cache" / split / "gap.npy").astype(np.float32))
    for k in ("gen", "fuse"):
        f = Path(__file__).resolve().parent / "cache" / split / f"{k}.npy"
        if f.exists(): d[k] = np.load(f).astype(np.float32)
    return d

def _shape1(y): return shape(y.astype(np.float64), PARAMS).astype(np.float32)

def _pesq1(args):
    from pesq import pesq
    c, y = args
    y = np.asarray(y, np.float64); y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))
    y = np.round(y * 32767) / 32767
    try: p = float(pesq(FS, np.asarray(c, np.float64), y, "wb"))
    except Exception: p = float("nan")
    n = c - y[:len(c)]
    s = 10 * np.log10(np.sum(c ** 2) / (np.sum(n ** 2) + 1e-12) + 1e-12)
    return p, s

_POOL = None
def pool():
    global _POOL
    if _POOL is None: _POOL = get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2))
    return _POOL

def shape_all(Y): return np.stack(pool().map(_shape1, list(Y), chunksize=8))

def score(C, Y):
    r = np.array(pool().map(_pesq1, list(zip(C, Y)), chunksize=8)); return r[:, 0], r[:, 1]

def paired(a, b):
    d = a - b; return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d)), int((d > 1e-4).sum()), int((d < -1e-4).sum())
