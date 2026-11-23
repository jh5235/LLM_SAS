"""Exactness test for template matches: per-block best lag offset of the template against x - s_hat.

An exact copy of the noise gives offset 0 in (almost) every block; a merely similar (periodic) noise gives
scattered offsets. Returns the fraction of blocks whose best offset is within +-1 sample of 0.
"""
import numpy as np


def block_consistency(e, match_segs, block=4000, max_off=24):
    """e: noise estimate (x - s_hat); match_segs: list of (template, lag, start, end, free) per match."""
    n = len(e)
    good = tot = 0
    for T, lag, start, end, free in match_segs:
        for b0 in range(start, end - block + 1, block):
            b1 = b0 + block
            if not free[b0 - start:b1 - start].all():
                continue
            seg = e[b0:b1]
            best, bo = -1.0, None
            for off in range(-max_off, max_off + 1):
                lo, hi = b0 + lag + off, b1 + lag + off
                if lo < 0 or hi > len(T):
                    continue
                t = T[lo:hi]
                c = float(np.dot(seg, t) / np.sqrt(np.dot(seg, seg) * np.dot(t, t) + 1e-30))
                if c > best:
                    best, bo = c, off
            if bo is None:
                continue
            tot += 1
            good += abs(bo) <= 1
    return (good / tot if tot else np.nan), tot
