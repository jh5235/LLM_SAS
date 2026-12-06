"""공통: 모델 로딩, 과제 데이터 읽기, PESQ/SNR 평가."""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch
from pesq import pesq

from model.tfgridnet import TFGridNet

FS = 16000
HERE = os.path.dirname(os.path.abspath(__file__))


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TFGridNet(**ckpt["cfg"])
    model.load_state_dict(ckpt["model"])  # strict: 키가 하나라도 다르면 중단
    return model.to(device), ckpt["cfg"]


def read_set(root):
    """samples.csv의 행마다 (noisy, clean, meta)를 읽는다."""
    items = []
    base = os.path.dirname(os.path.abspath(root))
    with open(os.path.join(root, "samples.csv"), encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            # CSV 경로는 데이터 루트(split 폴더의 상위) 기준: train/clean/...
            noisy, _ = sf.read(os.path.join(base, row["noisy_path"]), dtype="float32")
            clean, _ = sf.read(os.path.join(base, row["clean_path"]), dtype="float32")
            items.append((noisy, clean, row))
    return items


@torch.no_grad()
def enhance(model, waves, device, batch=16):
    """길이가 같은 파형들을 배치로 처리한다."""
    model.eval()
    out = []
    for i in range(0, len(waves), batch):
        x = torch.from_numpy(np.stack(waves[i:i + batch])).to(device)
        out.extend(model(x, sr=FS).float().cpu().numpy())
    return out


def _score(pair):
    ref, est = (a.astype("float64") for a in pair)
    snr = 10 * np.log10((ref ** 2).sum() / (((ref - est) ** 2).sum() + 1e-12))
    return pesq(FS, ref, est, "wb"), snr


def evaluate(model, items, device, pool: ProcessPoolExecutor, batch=16, post=False):
    """items = read_set() 결과. 파일별 (PESQ, SNR) 배열(N, 2)을 돌려준다. post=True면 성형 후처리 후 채점."""
    est = enhance(model, [it[0] for it in items], device, batch)
    if post:
        from shaping import shape
        est = [shape(e, use_gate=False).astype("float32") for e in est]
    return np.array(list(pool.map(_score, [(it[1], e) for it, e in zip(items, est)], chunksize=8)))
