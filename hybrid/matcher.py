"""Improved template matcher (based on nr_ref.refnoise.find_matches).

Changes:
1. the exactness test (cancellation depth) refits the gain on the TF bins the template dominates, so a gain
   biased by the speech/template cross-term no longer rejects a correct alignment (low-frequency wind etc.);
2. pure-tone timelines are allowed (they are verified by the same exactness test);
3. every coarse peak of every island is a candidate (not only the best-NCC lag per island), and accepted
   candidates are ranked by explained energy, so a full-length alignment beats a short partial one.
"""
import numpy as np
from nr_ref.refnoise import _decimated_bank, _score, _best_full_lag, _view, VIEWS


def _stft(x, n_fft=512, hop=256):
    w = np.hanning(n_fft)
    m = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(m)[:, None]
    return np.fft.rfft(x[idx] * w, axis=1)


def robust_depth(xs, seg, g0, dom=1.0, iters=3):
    """(depth, gain): depth = residual/observed energy on bins where the template dominates, with the gain
    refitted on those bins (minimises the depth for the given bin set)."""
    if len(xs) < 768:
        return 1.0, g0
    from scipy.ndimage import uniform_filter
    X, B0 = _stft(xs), _stft(seg)
    PX = np.abs(X) ** 2 + 1e-20
    PXs = uniform_filter(PX, (3, 3), mode="nearest")
    g = g0
    sel = None
    for _ in range(iters):
        PB = (g ** 2) * np.abs(B0) ** 2
        sel = PB > dom * PXs
        if sel.sum() < 50:
            return 1.0, g
        g = float(np.sum(np.real(X[sel] * np.conj(B0[sel]))) / (np.sum(np.abs(B0[sel]) ** 2) + 1e-30))
    depth = float(np.sum(np.abs(X[sel] - g * B0[sel]) ** 2) / np.sum(PX[sel]))
    return depth, g


def find_matches2(x, bank, min_ncc=0.10, max_matches=4, min_len=4000, top_k=40, max_depth=0.17, n_peaks=3,
                  exact_depth=0.06, allow_tonal=True, exclude=None):
    n = len(x)
    dec = _decimated_bank(bank)
    found = []
    resid = x.astype(np.float64).copy()
    covered = np.zeros(n, bool)
    for _ in range(max_matches):
        xv = {v: _view(resid, *v) for v in VIEWS}
        caches = {v: {} for v in VIEWS}
        sc = {}
        for j in range(len(bank)):
            if (dec["tonal"][j] and not allow_tonal) or (exclude and bank[j][0] in exclude):
                continue
            T = bank[j][1]
            for v in VIEWS:
                _, lg = _score(dec, v, j, xv[v], caches[v], n_peaks)
                for l in lg:
                    ncc, lag = _best_full_lag(resid, T, l * v[1], v[1])
                    key = (j, lag)
                    if key not in sc or ncc > sc[key]:
                        sc[key] = ncc
        cands = sorted(((ncc, j, lag) for (j, lag), ncc in sc.items()), key=lambda t: -t[0])
        best = None
        for ncc0, j, lag in cands[:top_k]:
            if ncc0 < min_ncc:
                break
            T = bank[j][1].astype(np.float64)
            start, end = max(0, -lag), min(n, len(T) - lag)
            if end - start < min_len:
                continue
            free = ~covered[start:end]
            if free.sum() < min_len:
                continue
            seg = T[start + lag:end + lag] * free; xs = resid[start:end] * free
            g0 = float(np.dot(xs, seg) / (np.dot(seg, seg) + 1e-30))
            depth, g = robust_depth(xs, seg, g0)
            if depth > max_depth:
                continue
            explained = float(g * g * np.dot(seg, seg))
            tier = 0 if depth <= exact_depth else 1
            if best is None or (tier, -explained) < (best[8], -best[7]):
                best = (ncc0, j, lag, start, end, ncc0, depth, explained, tier, g)
        if best is None:
            break
        ncc, j, lag, start, end, rel, depth, _, _, g = best
        T = bank[j][1].astype(np.float64)
        free = ~covered[start:end]
        seg = T[start + lag:end + lag] * free
        resid[start:end] -= g * seg
        found.append((j, lag, start, end, rel, ncc, depth, g, free.copy()))
        covered[start:end] |= free
        if covered.mean() > 0.98:
            break
    return found


def cancel2(x, bank, fade=160, **kw):
    n = len(x)
    matches = find_matches2(x, bank, **kw)
    y = x.astype(np.float64).copy()
    cov = np.zeros(n)
    for j, lag, start, end, score, ncc, depth, g, free in matches:
        T = bank[j][1].astype(np.float64)
        y[start:end] -= g * T[start + lag:end + lag] * free
        cov[start:end][free] = 1.0
    if fade and cov.any() and not cov.all():
        k = np.hanning(2 * fade + 1); k /= k.sum()
        cov = np.convolve(cov, k, mode="same")
    return y, cov, matches
