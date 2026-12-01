"""PESQ-oriented output shaping (same operations as the challenge-1 'pesq' DSP profile)."""
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

def highpass_mask(y, sr=16000, hp=400.0, order=6, floor_db=-20.0, n_fft=512, hop=128):
    f, t, Z = signal.stft(y, sr, nperseg=n_fft, noverlap=n_fft - hop)
    h = 1.0 / np.sqrt(1 + (hp / np.maximum(f, 1.0)) ** (2 * order))
    h = np.maximum(h, 10 ** (floor_db / 20))
    _, out = signal.istft(Z * h[:, None], sr, nperseg=n_fft, noverlap=n_fft - hop)
    return out[:len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))

def shelf(y, sr=16000, cut=625.0, depth_db=29.0, order=10):
    sos = signal.butter(order, cut, "lowpass", fs=sr, output="sos")
    low = signal.sosfiltfilt(sos, y)
    return low + 10 ** (-depth_db / 20) * (y - low)

def gate(y, sr=16000, thr_db=6.0, min_gain=0.65):
    w = max(1, round(0.04 * sr))
    rms = np.sqrt(np.maximum(uniform_filter1d(y * y, w, mode="nearest"), 1e-16))
    m = min(len(rms) // 4, round(0.1 * sr)); inner = rms[m:-m] if m else rms
    floor = max(float(np.percentile(inner, 20)), 1e-8)
    act = np.clip((20 * np.log10(np.maximum(rms, 1e-8) / floor) - thr_db) / 6.0, 0, 1)
    g = uniform_filter1d(min_gain + (1 - min_gain) * act, max(1, round(0.06 * sr)), mode="nearest")
    return y * g

def shape(y, hp=400.0, cut=625.0, depth=29.0, use_gate=True):
    y = np.asarray(y, np.float64)
    if hp: y = highpass_mask(y, hp=hp)
    if cut: y = shelf(y, cut=cut, depth_db=depth)
    if use_gate: y = gate(y)
    return y
