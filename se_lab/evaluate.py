"""Validation PESQ-WB of a run (or several), with per-category / per-SNR breakdown.

usage: python evaluate.py runs/<name> [runs/<name2> ...] [--which best.pt] [--save]
--save writes analysis/val_<run>.csv (per file) so runs can be compared or ensembled later.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load_split, pesq_batch
from models import build

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--which", default="best.pt")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--save", action="store_true")
args = ap.parse_args()
torch.set_num_threads(args.threads)

man, V = load_split("validation")
pesq_batch(V[:2, 1], V[:2, 0])


def load_model(run, which):
    cfg = json.loads((Path(run) / "config.json").read_text())
    m = build(cfg["model"], **json.loads(cfg["kw"]))
    m.load_state_dict(torch.load(Path(run) / which, map_location="cpu"))
    return m.eval()


@torch.no_grad()
def enhance(m, X):
    return np.concatenate([m(torch.from_numpy(X[k:k + 16]))["wave"].numpy() for k in range(0, len(X), 16)])


if __name__ == "__main__":
    base = np.array(pesq_batch(V[:, 1], V[:, 0]))
    table = man[["segment_id", "noise_collection", "noise_category", "noise_code", "target_snr_db"]].copy()
    table["noisy"] = base
    for run in args.runs:
        est = enhance(load_model(run, args.which), V[:, 0])
        sc = np.array(pesq_batch(V[:, 1], est))
        name = Path(run).name
        table[name] = sc
        print(f"{name}: mean PESQ-WB {np.nanmean(sc):.4f}  (noisy {base.mean():.4f})", flush=True)
        if args.save:
            os.makedirs("analysis", exist_ok=True)
            np.save(f"analysis/val_est_{name}.npy", est.astype(np.float32))
    cols = ["noisy"] + [Path(r).name for r in args.runs]
    pd.set_option("display.width", 200)
    print(table.groupby("noise_collection")[cols].mean().round(3).to_string())
    print(table.groupby("target_snr_db")[cols].mean().round(3).to_string())
    print(table.groupby("noise_category")[cols].agg("mean").round(2).sort_values(cols[-1]).to_string())
    if args.save:
        table.to_csv(f"analysis/val_scores_{'_'.join(cols[1:])}.csv", index=False, encoding="utf-8-sig")
