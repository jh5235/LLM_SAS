"""Stationary-tone noise model estimated from the noisy input itself.

Candidates are narrow peaks of the whole-file spectrum. Each candidate frequency is refined on a fine grid and
its amplitude/phase fitted by least squares. A candidate is kept only if the tone is also present, at its
fitted level, in the quietest frames of the file (speech harmonics are not; a stationary tone is).
Returns the fitted tone waveform (a noise model), the share of the quiet-frame energy it explains, and the
frequencies.
"""
import numpy as np

N_FFT, HOP = 512, 256


def _frames(x):
    m = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(m)[:, None]
    return np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)


def _fit(x, freqs, t):
    A = np.concatenate([np.stack([np.cos(2 * np.pi * g * t), np.sin(2 * np.pi * g * t)], 1) for g in freqs], 1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return A, coef


def fit_tones(x, sr=16000, max_cand=10, peak_db=15.0, tol_db=3.0, quiet=0.2):
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < sr:
        return np.zeros(n), 0.0, []
    t = np.arange(n) / sr
    nfft = 1 << (4 * n - 1).bit_length()
    X = np.abs(np.fft.rfft(x * np.hanning(n), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / sr)
    from scipy.ndimage import median_filter
    floor = median_filter(X, size=401, mode="nearest") + 1e-20
    cand = np.flatnonzero((X > floor * 10 ** (peak_db / 10)) & (f > 40) & (f < sr / 2 - 40))
    cand = [k for k in cand if X[k] >= X[max(0, k - 1)] and X[k] >= X[min(len(X) - 1, k + 1)]]
    cand = sorted(cand, key=lambda k: -X[k])
    chosen = []
    for k in cand:
        if len(chosen) >= max_cand:
            break
        if all(abs(f[k] - c) >= 20 for c in chosen):
            chosen.append(float(f[k]))
    if not chosen:
        return np.zeros(n), 0.0, []
    refined = []
    for f0 in chosen:
        grid = f0 + np.linspace(-sr / nfft, sr / nfft, 41)
        e = [abs(np.dot(x, np.exp(-2j * np.pi * g * t))) for g in grid]
        refined.append(float(grid[int(np.argmax(e))]))
    Zx = _frames(x)
    Ex = (np.abs(Zx) ** 2).sum(1)
    q = Ex <= np.percentile(Ex, 100 * quiet)
    keep = []
    for g in refined:
        A, coef = _fit(x, [g], t)
        tone = A @ coef
        Zt = _frames(tone)
        b = int(round(g / (sr / N_FFT)))
        sl = slice(max(0, b - 1), b + 2)
        pt = (np.abs(Zt[:, sl]) ** 2).sum(1)           # the tone's own power in its bins (constant)
        px = (np.abs(Zx[:, sl]) ** 2).sum(1)
        dev = 10 * np.log10(px[q] / (pt[q] + 1e-20) + 1e-20)
        if np.all(np.abs(dev) < tol_db):                # present at its fitted level in every quiet frame
            keep.append(g)
    if not keep:
        return np.zeros(n), 0.0, []
    A, coef = _fit(x, keep, t)
    nh = A @ coef
    Er = (np.abs(_frames(x - nh)) ** 2).sum(1)
    share = 1.0 - Er[q].sum() / (Ex[q].sum() + 1e-20)
    return nh, float(share), keep
