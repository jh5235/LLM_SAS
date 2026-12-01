"""Mean PESQ-WB (and SNR) of an output folder against clean references, matched by file name.

usage:
  python eval_pesq.py --clean <dir of clean wavs> --out <dir of enhanced wavs> [--csv result.csv]
  python eval_pesq.py --data <challenge folder> --out <dir>        # real Validation (clean from samples.csv)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf


def score(args):
    from pesq import pesq
    ref, deg = args
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    try:
        p = float(pesq(16000, ref, deg, "wb"))
    except Exception:
        p = float("nan")
    snr = 10 * np.log10(np.sum(ref ** 2) / (np.sum((ref - deg) ** 2) + 1e-20))
    return p, snr


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--clean")
ap.add_argument("--data")
ap.add_argument("--csv")
ap.add_argument("--jobs", type=int, default=8)
a = ap.parse_args()
out = Path(a.out)
if a.data:
    man = pd.read_csv(Path(a.data) / "validation" / "samples.csv")
    pairs = [(Path(a.data) / c, out / Path(n).name, Path(n).name, coll)
             for c, n, coll in zip(man.clean_path, man.noisy_path, man.noise_collection)]
else:
    pairs = [(p, out / p.name, p.name, "-") for p in sorted(Path(a.clean).glob("*.wav"))]
refs = [sf.read(c, dtype="float64")[0] for c, _, _, _ in pairs]
degs = [sf.read(o, dtype="float64")[0] for _, o, _, _ in pairs]
with ProcessPoolExecutor(a.jobs) as ex:
    res = list(ex.map(score, zip(refs, degs), chunksize=4))
df = pd.DataFrame({"file": [n for _, _, n, _ in pairs], "group": [g for _, _, _, g in pairs],
                   "pesq_wb": [r[0] for r in res], "snr_db": [r[1] for r in res]})
print(f"{out}: files {len(df)}  PESQ-WB {df.pesq_wb.mean():.4f}  SNR {df.snr_db.mean():.2f} dB  (nan {df.pesq_wb.isna().sum()})")
if a.data:
    print(df.groupby("group")[["pesq_wb", "snr_db"]].mean().round(3).to_string())
if a.csv:
    df.to_csv(a.csv, index=False)
