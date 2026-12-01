"""Pseudo-unseen validation set: Validation clean speech + babble synthesised from 10 held-out TRAIN speakers
(the last 10 speaker ids; make_dataset.py never uses them as babble talkers when --holdout_babble_speakers is on),
mixed at each Validation file's own target SNR. Stands in for the hidden test's unseen speech-like noises.

usage: python make_pseudo_babble.py --data <deep_learning_noise_reduction_challenge> --out pseudo_babble6 [--talkers 6]
writes pseudo_babble6/noisy/*.wav (Validation file names) and pseudo_babble6/clean/*.wav
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--talkers", type=int, default=6)
a = ap.parse_args()
root, out = Path(a.data), Path(a.out)
rng = np.random.default_rng(2026 + a.talkers)
tman = pd.read_csv(root / "train" / "samples.csv")
spk = tman.segment_id.str.slice(0, 10).values
poolB = sorted(set(spk))[-10:]
talk = [sf.read(root / p, dtype="float64")[0] for p, s in zip(tman.clean_path, spk) if s in poolB]
vman = pd.read_csv(root / "validation" / "samples.csv")
(out / "noisy").mkdir(parents=True, exist_ok=True); (out / "clean").mkdir(parents=True, exist_ok=True)
for r in vman.itertuples():
    c = sf.read(root / r.clean_path, dtype="float64")[0]
    b = np.zeros(len(c))
    for j in rng.choice(len(talk), a.talkers, replace=False):
        seg = np.roll(talk[j], rng.integers(0, len(talk[j])))[:len(c)]
        b += seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
    g = math.sqrt(np.sum(c ** 2) / (np.sum(b ** 2) * 10 ** (r.target_snr_db / 10)))
    x = c + g * b
    sc = 0.99 / np.abs(x).max() if np.abs(x).max() > 0.99 else 1.0
    name = Path(r.noisy_path).name
    sf.write(out / "noisy" / name, x * sc, 16000, subtype="PCM_16")
    sf.write(out / "clean" / name, c * sc, 16000, subtype="PCM_16")
print("written", len(vman), "files to", out)
