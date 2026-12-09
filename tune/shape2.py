"""매개변수로 조절하는 PESQ 성형 필터.

기본값(DEFAULT)은 3차 제출본 shaping.shape(y, use_gate=False)와 같은 결과를 냅니다
(400 Hz 고역통과, 바닥 -20 dB, 625 Hz 위 -29 dB 선반).
여기에 대역별 이득(eq_db)을 더할 수 있습니다. 대역 경계는 EQ_EDGES이고, 대역 중심 사이는
로그 주파수에서 선형 보간합니다. 성형 값을 바꿀 때 탐색과 추론이 같은 함수를 쓰도록
이 파일 하나만 씁니다.
"""
import json

import numpy as np
from scipy import signal

FS = 16000
N_FFT, HOP = 512, 128

DEFAULT = dict(hp=400.0, hp_order=6, floor_db=-20.0, cut=625.0, depth=29.0, shelf_order=10,
               eq_db=None)
# 대역별 이득을 줄 대역 경계(Hz). 8개 대역.
EQ_EDGES = [0, 250, 500, 750, 1000, 1500, 2500, 4000, 8000]


def eq_curve(f, eq_db):
    """대역별 이득(dB 리스트) -> 주파수 축 f에서의 선형 이득."""
    edges = np.asarray(EQ_EDGES, float)
    centers = np.sqrt(np.maximum(edges[:-1], 60.0) * edges[1:])  # 로그 중심
    g_db = np.interp(np.log(np.maximum(f, 1.0)), np.log(centers), np.asarray(eq_db, float))
    return 10 ** (g_db / 20)


def stft_mask(y, hp, hp_order, floor_db, eq_db):
    f, _, Z = signal.stft(y, FS, nperseg=N_FFT, noverlap=N_FFT - HOP)
    h = np.ones_like(f)
    if hp:
        h = 1.0 / np.sqrt(1 + (hp / np.maximum(f, 1.0)) ** (2 * hp_order))
        h = np.maximum(h, 10 ** (floor_db / 20))
    if eq_db is not None and any(abs(g) > 1e-9 for g in eq_db):
        h = h * eq_curve(f, eq_db)
    _, out = signal.istft(Z * h[:, None], FS, nperseg=N_FFT, noverlap=N_FFT - HOP)
    return out[:len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))


def shelf(y, cut, depth, order):
    sos = signal.butter(int(order), cut, "lowpass", fs=FS, output="sos")
    low = signal.sosfiltfilt(sos, y)
    return low + 10 ** (-depth / 20) * (y - low)


def shape(y, p=None):
    """p: DEFAULT와 같은 키를 가진 dict (빠진 키는 DEFAULT 값)."""
    q = dict(DEFAULT)
    if p:
        q.update(p)
    y = np.asarray(y, np.float64)
    if q["hp"] or q["eq_db"] is not None:
        y = stft_mask(y, q["hp"], q["hp_order"], q["floor_db"], q["eq_db"])
    if q["cut"]:
        y = shelf(y, q["cut"], q["depth"], q["shelf_order"])
    return y


def finalize(y, n):
    """inference.py와 같은 마무리: 길이 맞춤 -> 클리핑 방지 -> 16-bit 양자화."""
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))
    return np.round(y * 32767) / 32767


def load_params(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("params", d)
