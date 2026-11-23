"""Validation PESQ of waveform averages of saved validation outputs (analysis/val_est_<run>.npy from evaluate.py --save).

usage: python ensemble.py runA runB [runC ...]   -> every subset of size >= 2, plus optional weights search for pairs
"""
import itertools, sys
import numpy as np
from common import load_split, pesq_batch

_, V = load_split("validation")
names = sys.argv[1:]
est = {n: np.load(f"analysis/val_est_{n}.npy") for n in names}
single = {n: np.nanmean(pesq_batch(V[:, 1], est[n])) for n in names}
for n in names:
    print(f"{n}: {single[n]:.4f}")
for k in range(2, len(names) + 1):
    for combo in itertools.combinations(names, k):
        avg = np.mean([est[n] for n in combo], axis=0)
        print(f"avg{combo}: {np.nanmean(pesq_batch(V[:, 1], avg)):.4f}", flush=True)
