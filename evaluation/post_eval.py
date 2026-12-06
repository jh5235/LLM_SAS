"""GAP Predictor 원본 출력에 00_git의 PESQ 성형 필터를 후처리로 걸어 PESQ-WB/SNR을 비교한다.
python analysis/shaping/post_eval.py [ckpt]"""
import sys, glob, os, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf, torch
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(Path(__file__).parent))
from common import enhance, load_model, FS
from shaping import shape

VARIANTS = {
    "raw": None,
    "hp400+shelf29": dict(hp=400, cut=625, depth=29, use_gate=False),   # B_shaped 학습 목표와 동일
    "hp400+shelf29+gate": dict(hp=400, cut=625, depth=29, use_gate=True),
    "hp400+shelf15": dict(hp=400, cut=625, depth=15, use_gate=False),
    "hp400": dict(hp=400, cut=0, use_gate=False),
    "shelf29": dict(hp=0, cut=625, depth=29, use_gate=False),
}

def score(args):
    clean, est = args
    from pesq import pesq
    out = {}
    for k, v in VARIANTS.items():
        y = est if v is None else shape(est, **v)
        y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))
        n = min(len(clean), len(y))
        try: p = pesq(FS, clean[:n], y[:n], "wb")
        except Exception: p = np.nan
        snr = 10 * np.log10(np.sum(clean**2) / (np.sum((clean[:n] - y[:n])**2) + 1e-12))
        out[k] = (p, snr)
    return out

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/ckpt/Predictor.pt"
    dev = "cuda"
    model, _ = load_model(ckpt, dev)
    res = {}
    for name, d in [("validation", HERE/"data/challenge/validation"), ("unseen", HERE/"data/external/unseen")]:
        files = sorted(str(p) for p in (d/"noisy").glob("*.wav"))
        pairs = []
        for f in files:
            x, _ = sf.read(f, dtype="float32"); c, _ = sf.read(d/"clean"/os.path.basename(f).replace("_noisy", ""), dtype="float64")
            with torch.no_grad(): y = enhance(model, [x], dev)[0]
            pairs.append((c, np.asarray(y, np.float64)))
        with ProcessPoolExecutor(16) as ex: sc = list(ex.map(score, pairs))
        res[name] = {k: (float(np.nanmean([s[k][0] for s in sc])), float(np.mean([s[k][1] for s in sc])),
                         int(sum(s[k][0] > s["raw"][0] for s in sc))) for k in VARIANTS}
        print(name, len(files))
        for k, (p, s, b) in res[name].items(): print(f"  {k:22s} PESQ {p:.4f}  SNR {s:6.2f}  better {b}/{len(files)}")
    json.dump(res, open(Path(__file__).parent/"post_eval.json", "w"), indent=1)
main()
