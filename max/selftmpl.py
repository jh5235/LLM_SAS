"""Self-template noise cancellation: a noise that repeats inside the file (short clip looped by the data generator)
is estimated from the file's own other periods, with a DL speech estimate removing the speech first.

Only the noisy input is used. Detection of the repetition lags reuses the challenge-1 detector (whitened
autocorrelation + exactness verification, FINAL/denoise/xmatch + repeat.select_copies); the estimator is new:

  e = x - s_hat                                  (noise + speech-estimation error)
  N_hat(f,t) = sum_k w_k E(f, t - tau_k) / sum_k w_k,   w_k = 1 / (|S_hat(f, t - tau_k)|^2 + eps)
  y = x - istft(N_hat)        on the samples that have at least one copy; s_hat = DL(y); repeat

The weights trust a copy where the speech at that copy's position is weak; the file's own position is never used,
so its own speech is not subtracted.
"""
import sys
from pathlib import Path
import numpy as np

# 1차 챌린지 반복 검출기(FINAL/denoise)를 max/denoise1 로 옮겨 둠

N_FFT, HOP = 512, 128


def detect_lags(x, sr=16000):
    """Repetition lags (samples, both signs) inside x, from the challenge-1 detector. [] when none."""
    from max.denoise1 import xmatch, repeat
    p = dict(repeat.DEFAULTS)
    cands = xmatch.find_candidates([np.asarray(x, np.float64)], sr=sr, thr=p["thr"], thr_self=p["thr_self"],
                                   cross=False, min_overlap=p["min_overlap"], min_self_lag=p["min_overlap"],
                                   threads=1)
    if not cands:
        return []
    copies = repeat.select_copies([np.asarray(x, np.float64)], cands, p, map)[0]
    return sorted({int(t) for (_, t, _) in copies})


def _shift(z, tau):
    """z(t - tau) with zeros outside, and the validity mask."""
    n = len(z); out = np.zeros(n); valid = np.zeros(n, bool)
    if tau >= 0:
        out[tau:] = z[:n - tau]; valid[tau:] = True
    else:
        out[:n + tau] = z[-tau:]; valid[:n + tau] = True
    return out, valid


def _stft(z):
    w = np.hanning(N_FFT + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (N_FFT // 2, N_FFT // 2)), N_FFT)[::HOP] * w
    return np.fft.rfft(fr, axis=-1)


def _istft(Z, n):
    w = np.hanning(N_FFT + 1)[:-1]
    fr = np.fft.irfft(Z, N_FFT, axis=-1) * w
    out = np.zeros(n + N_FFT); norm = np.zeros(n + N_FFT)
    for k, f in enumerate(fr):
        out[k * HOP:k * HOP + N_FFT] += f; norm[k * HOP:k * HOP + N_FFT] += w ** 2
    out = out[N_FFT // 2:N_FFT // 2 + n]; norm = norm[N_FFT // 2:N_FFT // 2 + n]
    return out / np.maximum(norm, 1e-8)


def cancel_self(x, speech_fn, lags, iters=4, eps_rel=1e-2):
    """Returns (y, coverage per sample in [0,1])."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if not lags:
        return x.copy(), np.zeros(n)
    y = x.copy()
    cov = np.zeros(n)
    for _ in range(iters):
        sh = speech_fn(y)
        e = x - sh
        num = 0; den = 0; anyv = np.zeros(n, bool)
        for tau in lags:
            es, v = _shift(e, tau)
            ss, _ = _shift(sh, tau)
            E, Ss = _stft(es * v), _stft(ss * v)
            Vf = _stft(v.astype(np.float64)).real[:, :1] / (np.hanning(N_FFT + 1)[:-1].sum())   # frame validity
            Vf = np.clip(Vf, 0, 1)
            w = Vf / (np.abs(Ss) ** 2 + eps_rel * np.mean(np.abs(E) ** 2) + 1e-12)
            num = num + w * E; den = den + w
            anyv |= v
        N = num / np.maximum(den, 1e-20)
        nh = _istft(N, n)
        cov = anyv.astype(np.float64)
        y = x - nh * cov
    return y, cov


def select_exact_lags(x, s_hat, lags, rel=0.97, floor=0.3):
    """Keep the lags whose copy of e = x - s_hat correlates best with e (the exact repetition period and its
    multiples). Merely similar lags of quasi-periodic noise (sirens, engines) correlate clearly less."""
    if not lags:
        return []
    e = np.asarray(x, np.float64) - s_hat
    score = {}
    for tau in lags:
        es, v = _shift(e, tau)
        if v.sum() < 4000:
            continue
        a, b = es[v], e[v]
        score[tau] = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b) + 1e-30))
    if not score:
        return []
    best = max(score.values())
    if best < floor:
        return []
    return sorted(t for t, c in score.items() if c >= rel * best)
