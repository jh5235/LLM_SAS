import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from multiprocessing import get_context
from common import load_split
from models import build
from lag_consistency import block_consistency
_B = None
def init():
    global _B
    from nr_ref.refnoise import load_bank
    _B = load_bank("bank/bank_train.npz")
def match(x):
    from matcher import cancel2
    y1, cov, m = cancel2(x.astype(np.float64), _B, allow_tonal=False)
    return [(mm[0], mm[1], mm[2], mm[3], mm[8]) for mm in m]
if __name__ == "__main__":
    man, V = load_split("validation")
    cur = pd.read_csv("analysis/pkg_val_out3_scores.csv"); h4 = pd.read_csv("analysis/hybrid4.csv")
    S = np.load("analysis/stage1b_validation.npz")
    nm = S["nmatch"]; depth = np.nan_to_num(S["depth"], nan=1.0)
    idx = np.flatnonzero(nm > 0)                      # every matched file, both collections
    with get_context("fork").Pool(4, initializer=init) as p:
        M = p.map(match, [V[i, 0] for i in idx], chunksize=1)
    init()
    torch.set_num_threads(4)
    cfg = json.loads(Path("model_speech/config.json").read_text())
    net = build(cfg["model"], **json.loads(cfg["kw"])); net.load_state_dict(torch.load("model_speech/weights.pt")); net.eval()
    rows = []
    for i, ms in zip(idx, M):
        x = V[i, 0].astype(np.float64)
        y1 = S["y1"][i].astype(np.float64)
        with torch.no_grad():
            sh = net(torch.from_numpy(y1[None].astype(np.float32)))["wave"][0].numpy().astype(np.float64)
        segs = [(_B[j][1].astype(np.float64), lag, st, en, fr) for j, lag, st, en, fr in ms]
        frac, nb = block_consistency(x - sh, segs)
        rows.append(dict(id=man.segment_id[i], coll=man.noise_collection[i], code=man.noise_code[i], depth=round(depth[i], 3),
                         cons=frac, nblk=nb, pesq=cur.pesq[i], F=h4["F (FINAL per-file)"][i]))
    d = pd.DataFrame(rows); d.to_csv("analysis/lagcons.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(d.sort_values("cons").head(25).round(3).to_string(index=False))
    print(d.groupby("coll").cons.describe().round(3))
