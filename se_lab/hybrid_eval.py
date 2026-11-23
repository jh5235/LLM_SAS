"""Combine stage 1 (template cancellation, analysis/stage1_validation.npz) with a DL model; validation PESQ.

usage: python hybrid_eval.py runs/<dl run> [--which best.pt]
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--which", default="best.pt")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])
S1 = np.load("analysis/stage1_validation.npz")
y1, cov, depth, nm, ref = S1["y1"], S1["cov"], S1["depth"], S1["nmatch"], S1["ref"]

cfg = json.loads((Path(a.run) / "config.json").read_text())
m = build(cfg["model"], **json.loads(cfg["kw"]))
m.load_state_dict(torch.load(Path(a.run) / a.which, map_location="cpu")); m.eval()


@torch.no_grad()
def dl(X):
    return np.concatenate([m(torch.from_numpy(np.ascontiguousarray(X[k:k + 16], np.float32)))["wave"].numpy()
                           for k in range(0, len(X), 16)])


x = V[:, 0]
dl_x, dl_y1 = dl(x), dl(y1)
full = (cov.mean(1) >= 0.98) & (np.nan_to_num(depth, nan=1.0) <= 0.13)
matched = nm > 0
variants = {
    "noisy": x,
    "ref_pipeline(ch1)": ref,
    "y1_only": y1,
    "DL(x)": dl_x,
    "H1 cov*y1+(1-cov)*DL(x)": np.where(matched[:, None], cov * y1 + (1 - cov) * dl_x, dl_x),
    "H2 cov*DL(y1)+(1-cov)*DL(x)": np.where(matched[:, None], cov * dl_y1 + (1 - cov) * dl_x, dl_x),
    "H3 DL(y1)": dl_y1,
    "H4 full->y1 else DL(y1)": np.where(full[:, None], y1, dl_y1),
    "H5 full->y1 else H1": np.where(full[:, None], y1, np.where(matched[:, None], cov * y1 + (1 - cov) * dl_x, dl_x)),
}
res = man[["segment_id", "noise_collection", "noise_category"]].copy()
for k, v in variants.items():
    res[k] = pesq_batch(V[:, 1], v)
cols = list(variants)
pd.set_option("display.width", 250)
print(f"files fully covered by exact templates: {full.sum()} / {len(full)}, matched: {matched.sum()}")
print(res[cols].mean().round(4).to_string())
print(res.groupby("noise_collection")[cols].mean().round(3).T.to_string())
res.to_csv(f"analysis/hybrid_{Path(a.run).name}.csv", index=False, encoding="utf-8-sig")
