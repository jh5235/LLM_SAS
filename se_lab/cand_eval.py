import sys, numpy as np, pandas as pd, soundfile as sf
from pathlib import Path
from common import ROOT, pesq_batch
def scores(split):
    z = np.load(f"/root/nx/cand_{split}.npz")
    man = pd.read_csv(ROOT / split / "samples.csv"); man["name"] = man.noisy_path.map(lambda p: Path(p).name)
    man = man.set_index("name").loc[z["names"]]
    S = np.stack([sf.read(ROOT / p, dtype="float64")[0] for p in man.clean_path])
    c = {k: z[k] for k in ["F", "N", "C", "D11k", "D5k"]}
    c["avgFN"] = (c["F"] + c["N"]) / 2; c["avgFD"] = (c["F"] + c["D11k"]) / 2; c["avgFND"] = (c["F"] + c["N"] + c["D11k"]) / 3
    r = pd.DataFrame({"code": man.noise_code.values})
    for k, v in c.items(): r[k] = pesq_batch(S, v)
    return r
split = sys.argv[1]
r = scores(split); r.to_csv(f"analysis/cand_{split}.csv", index=False)
cols = [c for c in r.columns if c != "code"]
print(r[cols].mean().round(3).to_string()); print(r.groupby("code")[cols].mean().round(2).to_string())
