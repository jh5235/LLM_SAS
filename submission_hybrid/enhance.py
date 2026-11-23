"""2026 신호 및 시스템 2차 챌린지 — hybrid speech denoiser (deep learning + learned noise templates + DSP).

Usage (CPU only):
    python enhance.py --input input --output output [--jobs 4]

Every WAV in the input folder gives one WAV with the same name in the output folder (same sampling rate,
channel count, number of samples and sample format). Only the noisy input files, the trained network
weights (weights/) and the noise templates learned from the training data (bank/) are read.

Per file (16 kHz mono, at least 1 s):
  1. noise-template matching: the input is matched against noise templates estimated from the training data
     (noise = noisy - clean of every training pair, aligned and stitched per noise type); an exact match is
     subtracted in the time domain;
  2. deep-learning gain refinement: a frame-level Conformer speech-enhancement network (trained on the
     training set) estimates the speech; the template gain is re-fitted on speech-weighted STFT bins
     (until converged, at most 16 iterations), which removes the speech/noise cross-term bias of the plain least-squares gain;
  3. routing: when no template matches, or a NOISEX-92 template matches only approximately (cancellation depth
     > 0.13), the file is enhanced by the per-file DSP (noise PSD tracking, Log-MMSE, tone/impulse suppression,
     in-file repetition cancellation); with partial coverage the DSP output fills the uncovered samples.
Other files (different rate, multi-channel, shorter than 1 s) are processed by the per-file DSP.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, shutil, sys, tempfile, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BANK = HERE / "bank" / "noise_bank.npz"          # loaded from bank/noise_bank_part*.npz
WEIGHTS = HERE / "weights"
DSP_ABOVE = 0.13
FULL_THR = 0.98
LAG_REFINE = os.environ.get("LAG_REFINE", "0") == "1"
_BANK = None


def _init(bank_path):
    global _BANK
    from nr_ref.refnoise import load_bank
    _BANK = load_bank(bank_path)


def _is_nonspeech_code(code):
    """Template names of the 'Nonspeech' sound collection are N001..N100; the others are NOISEX-92 recordings."""
    return len(code) == 4 and code[0] == "N" and code[1:].isdigit()


def _stage1(x):
    from matcher import cancel2
    from nr_ref.pipeline import enhance_signal, REF
    try:
        y1, cov, matches = cancel2(x.astype(np.float64), _BANK, allow_tonal=False)
    except Exception:
        return None
    if not matches:                       # no template: the challenge-1 DSP output joins the ensemble
        return y1, cov, np.nan, 0, None, True, [], enhance_signal(x.astype(np.float64))
    depth = max(m[6] for m in matches)
    noisex = any(not _is_nonspeech_code(_BANK[m[0]][0]) for m in matches)
    if depth > DSP_ABOVE or cov.mean() >= FULL_THR:
        return y1, cov, depth, len(matches), None, noisex, matches, None
    nref = dict(REF["noise_prior"], wave=x - y1, mask=cov > 0.999)
    dsp_x = enhance_signal(x.astype(np.float64)) if noisex else None    # NOISEX partial: ensemble fill
    return y1, cov, depth, len(matches), enhance_signal(x, noise_ref=nref), noisex, matches, dsp_x


def _stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def _gain_stft(xx, sh, nn):
    X, Sh, Nn = _stft(xx), _stft(sh), _stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


def load_net(name="weights.pt", config="config.json"):
    import torch
    from models import build
    cfg = json.loads((WEIGHTS / config).read_text())
    net = build(cfg["model"], **json.loads(cfg["kw"]))
    sd = torch.load(WEIGHTS / name, map_location="cpu")
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return net.eval()


def _write(path, y, info):
    y = np.nan_to_num(np.asarray(y, np.float64))
    y = y[:info.frames] if len(y) >= info.frames else np.pad(y, (0, info.frames - len(y)))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.999:
        y = y * (0.999 / peak)
    sf.write(path, y, info.samplerate, subtype=info.subtype)


def run(input_dir, output_dir, jobs=4, iters=16, log=print):
    import torch
    from denoise.pipeline import process_folder
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input folder not found: {input_dir}")
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not paths:
        raise ValueError(f"no WAV files in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="denoise_"))
    try:
        process_folder(input_dir, tmp, cross_file=False, jobs=jobs, log=lambda *a, **k: None)
        log(f"[1/3] per-file DSP: {len(paths)} files ({time.time() - t0:.0f}s)")
        infos = [sf.info(p) for p in paths]
        elig = [k for k, i in enumerate(infos) if i.samplerate == 16000 and i.channels == 1 and i.frames >= 16000]
        xs = [np.nan_to_num(sf.read(paths[k], dtype="float64")[0]) for k in elig]
        with get_context("fork" if hasattr(os, "fork") else "spawn").Pool(
                jobs, initializer=_init, initargs=(str(BANK),)) as pool:
            st = pool.map(_stage1, xs, chunksize=1)
        n_match = sum(1 for s_ in st if s_ is not None and s_[3] > 0)
        log(f"[2/3] template matching: {n_match}/{len(xs)} files matched ({time.time() - t0:.0f}s)")
        torch.set_num_threads(max(1, jobs))
        net = load_net()                                         # speech estimator for the gain refinement
        net_nx = load_net("noisex.pt", "noisex_config.json")     # trained on NOISEX noise, PESQ-shaped target
        from nr_ref.refnoise import load_bank
        from nr_ref.pipeline import enhance_signal
        from lag_refine import refine
        from shaping import shape, gate
        bank = load_bank(str(BANK)) if LAG_REFINE else None

        def speech(z, model=net):
            with torch.no_grad():
                return model(torch.from_numpy(np.asarray(z, np.float32)[None]))["wave"][0].numpy().astype(np.float64)
        used = 0
        for k, x, res in zip(elig, xs, st):
            if res is None:
                continue
            y1, cov, depth, nm, base, noisex, matches, dsp_x = res
            info = infos[k]
            if nm == 0:
                # no template: equal-weight ensemble of the per-file DSP, the PESQ-shaped challenge-1 DSP and the
                # PESQ-shaped DL model (their errors differ, the average is better than each)
                F = sf.read(tmp / paths[k].name, dtype="float64")[0]
                y = (F + shape(dsp_x) + gate(speech(x, net_nx))) / 3.0
                _write(tmp / paths[k].name, y, info)
                used += 1
                continue
            if LAG_REFINE:
                yg = refine(x, matches, bank, speech, radius=3, iters=iters)[0]
            else:
                nh = x - y1
                mk = (cov > 0.5).astype(np.float64)
                c = 1.0
                if mk.sum() >= 1600:
                    for _ in range(iters):
                        sh = speech(x - c * nh)
                        c_new = _gain_stft(x * mk, sh * mk, nh * mk)
                        converged = abs(c_new - c) < 1e-4 * max(abs(c), 1e-6)
                        c = c_new
                        if converged:
                            break
                yg = x - c * nh
            if depth > DSP_ABOVE:              # approximate match: DSP clean-up of the residual
                y = enhance_signal(yg)
                if noisex:
                    y = shape(y)
            elif noisex and base is not None and dsp_x is not None:
                # NOISEX-92 template covering only part of the file: PESQ-shaped template output where covered,
                # the three-way ensemble (as for files without a template) elsewhere
                F = sf.read(tmp / paths[k].name, dtype="float64")[0]
                ens = (F + shape(dsp_x) + gate(speech(x, net_nx))) / 3.0
                y = shape(cov * yg) + (1 - cov) * ens
            else:
                y = yg if base is None else cov * yg + (1 - cov) * base
                if noisex:                     # NOISEX-92 templates leave residual noise -> PESQ-shaped output
                    y = shape(y)
            _write(tmp / paths[k].name, y, info)
            used += 1
        log(f"[3/3] DL gain refinement / ensemble: {used} files ({time.time() - t0:.0f}s)")
        for p, info in zip(paths, infos):
            q = tmp / p.name
            oi = sf.info(q)
            if oi.frames != info.frames or oi.samplerate != info.samplerate or oi.channels != info.channels:
                raise RuntimeError(f"format check failed for {p.name}")
            shutil.copyfile(q, output_dir / p.name)
        log(f"done: {len(paths)} files -> {output_dir} ({time.time() - t0:.0f}s)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="input WAV folder (default: ./input)")
    ap.add_argument("--output", default=None, help="output WAV folder (default: ./output)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="worker processes")
    ap.add_argument("--bank", default=None, help=argparse.SUPPRESS)       # development: alternative template bank
    a = ap.parse_args()
    global BANK
    if a.bank:
        BANK = Path(a.bank)
    inp = Path(a.input) if a.input else (Path.cwd() / "input" if (Path.cwd() / "input").is_dir() else HERE / "input")
    out = Path(a.output) if a.output else inp.parent / "output"
    run(inp, out, jobs=a.jobs)


if __name__ == "__main__":
    main()
