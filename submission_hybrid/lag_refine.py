"""Joint lag + gain refinement of template matches with the DL speech estimate.

For each accepted match (island j, lag, start, end, free mask) the model is x = s + sum_k c_k T_k(lag_k + d_k).
Iterate: s_hat = DL(x - sum c_k T_k); for every match try d in [-R, R] and keep the (d, c) that minimise the
speech-weighted STFT residual of x - s_hat - (other matches) - c T_k(lag + d).
"""
import numpy as np


def _stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def seg_of(bank, n, match, d=0):
    j, lag, start, end, free = match[0], match[1] + d, match[2], match[3], match[8]
    T = bank[j][1]
    out = np.zeros(n)
    s0, e0 = max(start, -lag), min(end, len(T) - lag)
    if e0 - s0 <= 0:
        return out
    fr = free[s0 - start:e0 - start]
    out[s0:e0] = T[s0 + lag:e0 + lag].astype(np.float64) * fr
    return out


def refine(x, matches, bank, speech_fn, radius=3, iters=16, tol=1e-4, shift_gain=0.7):
    """Returns (y, gains, offsets)."""
    n = len(x)
    K = len(matches)
    d = [0] * K
    segs = [seg_of(bank, n, m) for m in matches]
    c = [float(m[7]) for m in matches]                  # stage-1 gains as the start
    for it in range(iters):
        nh = sum(ck * sk for ck, sk in zip(c, segs))
        sh = speech_fn(x - nh)
        Sh = _stft(sh)
        w = None
        changed = 0.0
        for k in range(K):
            rest = x - sh - (nh - c[k] * segs[k])
            R = _stft(rest)
            if w is None:
                Nk = _stft(segs[k])
                w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nk) ** 2) + 1e-12)
            best = None
            err0, c0 = np.inf, c[k]
            for dd in range(-radius, radius + 1):
                sk = seg_of(bank, n, matches[k], d[k] + dd) if dd else segs[k]
                Sk = _stft(sk)
                den = np.sum(w * np.abs(Sk) ** 2)
                if den <= 0:
                    continue
                ck = np.sum(w * np.real(R * np.conj(Sk))) / den
                err = np.sum(w * np.abs(R - ck * Sk) ** 2)
                if dd == 0:
                    err0, c0 = err, ck
                if best is None or err < best[0]:
                    best = (err, dd, ck, sk)
            if best is None:
                continue
            if best[1] != 0 and best[0] > shift_gain * err0:      # a lag change must clearly pay off
                best = (err0, 0, c0, segs[k])
            _, dd, ck, sk = best
            changed = max(changed, abs(ck - c[k]) / max(abs(c[k]), 1e-9), float(dd != 0))
            d[k] += dd; c[k] = ck; segs[k] = sk
            nh = sum(cj * sj for cj, sj in zip(c, segs))
        if changed < tol:
            break
    nh = sum(ck * sk for ck, sk in zip(c, segs))
    return x - nh, c, d
