"""Offline routing study on validation from analysis/components_val.npz (+ the NOISEX-shaped DL model)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import ROOT, pesq_batch
from shaping import shape, gate
from models import build

torch.set_num_threads(4)
Z = np.load("analysis/components_val.npz")
X, F, C, yg, base, hasbase, dsp_yg = (Z[k] for k in ("X", "F", "C", "yg", "base", "hasbase", "dsp_yg"))
cov, depth, nm, noisex = Z["cov"], Z["depth"], Z["nmatch"], Z["noisex"]
man = pd.read_csv(ROOT / "validation" / "samples.csv")
S = np.stack([__import__("soundfile").read(ROOT / p, dtype="float64")[0] for p in man.clean_path])
run = sys.argv[1] if len(sys.argv) > 1 else "runs/s1_noisex_shape"
cfg = json.loads(Path(run, "config.json").read_text())
m = build(cfg["model"], **json.loads(cfg["kw"])); m.load_state_dict(torch.load(Path(run, "best.pt"))); m.eval()
with torch.no_grad():
    D = np.concatenate([m(torch.from_numpy(X[k:k + 8].astype(np.float32)))["wave"].numpy() for k in range(0, len(X), 8)]).astype(np.float64)
D = np.stack([gate(v) for v in D])
n = len(X)
covm = cov.mean(1)
d = np.nan_to_num(depth, nan=0.0)
nomatch = nm == 0
approx = (nm > 0) & (d > 0.13)
tmpl = (nm > 0) & ~approx


def template_out(i):
    if hasbase[i]:
        return cov[i] * yg[i] + (1 - cov[i]) * base[i]
    return yg[i]


def build_variant(shape_nx_tmpl=False, unmatched="F", nx_approx="F", ns_approx="dsp_yg"):
    out = np.zeros_like(X)
    for i in range(n):
        if nomatch[i]:
            out[i] = {"F": F[i], "avg3": (F[i] + shape(C[i]) + D[i]) / 3}[unmatched]
        elif approx[i] and noisex[i]:
            out[i] = {"F": F[i], "sh_dsp_yg": shape(dsp_yg[i]), "avg3": (F[i] + shape(dsp_yg[i]) + D[i]) / 3}[nx_approx]
        elif approx[i]:
            out[i] = {"dsp_yg": dsp_yg[i], "sh_dsp_yg": shape(dsp_yg[i], depth=15.0)}[ns_approx]
        else:
            y = template_out(i)
            out[i] = shape(y) if (shape_nx_tmpl and noisex[i]) else y
    return out


V = {
    "V0 current": build_variant(),
    "V1 +shape NOISEX template": build_variant(shape_nx_tmpl=True),
    "V2 V1 + unmatched avg3": build_variant(shape_nx_tmpl=True, unmatched="avg3"),
    "V3 V2 + NOISEX approx sh(dsp(yg))": build_variant(shape_nx_tmpl=True, unmatched="avg3", nx_approx="sh_dsp_yg"),
    "V4 V2 + NOISEX approx avg3": build_variant(shape_nx_tmpl=True, unmatched="avg3", nx_approx="avg3"),
}
r = man[["segment_id", "noise_collection", "noise_code"]].copy()
for k, v in V.items():
    r[k] = pesq_batch(S, v)
cols = list(V)
pd.set_option("display.width", 220)
print(r[cols].mean().round(4).to_string())
print(r.groupby("noise_collection")[cols].mean().round(3).T.to_string())
r["route"] = np.where(nomatch, "nomatch", np.where(approx & noisex, "nx_approx", np.where(approx, "ns_approx", np.where(noisex, "nx_tmpl", "ns_tmpl"))))
print(r.groupby("route")[cols].agg(["mean"]).round(3).to_string())
print(r.groupby("route").size().to_string())
r.to_csv("analysis/route_eval.csv", index=False)
