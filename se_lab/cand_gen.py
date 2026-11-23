"""Candidate enhancements for NOISEX files of a split: F=FINAL per-file DSP, N=NOGPU per-file DSP,
C=challenge-1 DSP, D=DL (r1). usage: python cand_gen.py train|validation"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
from multiprocessing import get_context
import numpy as np, soundfile as sf, json
split = sys.argv[1]; src = Path(f"/root/nx/{'train' if split=='train' else 'val'}_in")
files = sorted(src.iterdir())
NOG = str(Path("../../NOGPU/denoise-dsp").resolve())

def nog(path):
    sys.path.insert(0, NOG)
    from denoise import batch
    x, sr = sf.read(path, dtype="float64")
    return batch.default_enhance(x, sr, "pesq", original_cutoff_hz=batch.original_low_cutoff(x, sr, "pesq")).astype(np.float32)

def ch1(path):
    from nr_ref.pipeline import enhance_signal
    x, sr = sf.read(path, dtype="float64")
    return enhance_signal(x).astype(np.float32)

if __name__ == "__main__":
    X = np.stack([sf.read(f, dtype="float32")[0] for f in files])
    with get_context("fork").Pool(4) as p:
        N = np.stack(p.map(nog, files, chunksize=4)); C = np.stack(p.map(ch1, files, chunksize=4))
    sys.path.insert(0, str(Path("../../FINAL").resolve()))
    from denoise.pipeline import process_folder
    out = Path(f"/root/nx/F_{split}"); process_folder(src, out, cross_file=False, jobs=4, log=lambda *a, **k: None)
    F = np.stack([sf.read(out / f.name, dtype="float32")[0] for f in files])
    import torch; torch.set_num_threads(4)
    from models import build
    D = {}
    for tag, w in [("D11k", "runs/r1_fconf_ph/best.pt"), ("D5k", "analysis/weights_step5000_fp16.pt")]:
        cfg = json.loads(Path("runs/r1_fconf_ph/config.json").read_text())
        m = build(cfg["model"], **json.loads(cfg["kw"])); sd = torch.load(w)
        m.load_state_dict({k: v.float() for k, v in sd.items()}); m.eval()
        with torch.no_grad():
            D[tag] = np.concatenate([m(torch.from_numpy(X[k:k+16]))["wave"].numpy() for k in range(0, len(X), 16)])
    np.savez(f"/root/nx/cand_{split}.npz", names=np.array([f.name for f in files]), X=X, F=F, N=N, C=C, **D)
    print("saved", split, len(files))
