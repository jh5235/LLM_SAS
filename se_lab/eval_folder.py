"""PESQ-WB of an output folder against the validation clean files (by file name)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from common import ROOT, pesq_batch
out = Path(sys.argv[1])
man = pd.read_csv(ROOT / "validation" / "samples.csv")
ref = np.stack([sf.read(ROOT / p, dtype="float64")[0] for p in man.clean_path])
est = []
for p in man.noisy_path:
    y, sr = sf.read(out / Path(p).name, dtype="float64")
    assert sr == 16000 and y.ndim == 1 and len(y) == ref.shape[1], p
    est.append(y)
sc = np.array(pesq_batch(ref, np.stack(est)))
man["pesq"] = sc
print(f"{out}: mean PESQ-WB {sc.mean():.4f}  files {len(sc)}  nan {np.isnan(sc).sum()}")
print(man.groupby("noise_collection").pesq.mean().round(3).to_string())
man[["segment_id", "noise_collection", "noise_code", "pesq"]].to_csv(out.parent / (out.name + "_scores.csv"), index=False)
