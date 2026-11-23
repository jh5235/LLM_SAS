"""End-to-end hybrid denoiser: input folder of noisy WAVs -> output folder (same names, rate, channels, length).

Per file (16 kHz mono, >= 1 s):
  1. noise-template matching against the template bank learned from the training data (matcher.cancel2),
     with the challenge-1 combination logic (DSP with a noise prior for parts the templates do not cover);
  2. DL gain refinement: a speech-enhancement network estimates the speech, the template gain is re-fitted on
     speech-weighted STFT bins (4 iterations);
  3. routing: no template match, or only an approximate one (cancellation depth > 0.13) -> per-file DSP
     (challenge-1 FINAL pipeline, file-independent mode); exact full coverage -> template output; partial
     coverage -> template output on the covered part, DSP elsewhere.
Only the noisy input files, the trained network weights and the template bank are read.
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
DSP_ABOVE = 0.13          # challenge-1 threshold: beyond this the template match is only approximate
FULL_THR = 0.98
_BANK = None


def _init(bank_path):
    global _BANK
    from nr_ref.refnoise import load_bank
    _BANK = load_bank(bank_path)


def _stage1(x):
    from matcher import cancel2
    from nr_ref.pipeline import enhance_signal, REF
    x = x.astype(np.float64)
    y1, cov, matches = cancel2(x, _BANK, allow_tonal=False)
    if not matches:
        return y1, cov, np.nan, 0, None
    depth = max(m[6] for m in matches)
    if depth > DSP_ABOVE or cov.mean() >= FULL_THR:
        return y1, cov, depth, len(matches), None
    nref = dict(REF["noise_prior"], wave=x - y1, mask=cov > 0.999)
    base = enhance_signal(x, noise_ref=nref)
    return y1, cov, depth, len(matches), base


def _stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def _gain_stft(xx, sh, nn):
    X, Sh, Nn = _stft(xx), _stft(sh), _stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


def run(input_dir, output_dir, bank_path, model_dir, jobs=4, iters=16, final_dsp_dir=None, log=print):
    import torch
    from models import build
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    t0 = time.time()
    # (a) per-file DSP for every file (also the output for files the hybrid does not handle)
    tmp = Path(tempfile.mkdtemp(prefix="dspF_"))
    try:
        sys.path.insert(0, str(final_dsp_dir or HERE))
        from denoise.pipeline import process_folder
        process_folder(input_dir, tmp, cross_file=False, jobs=jobs, log=lambda *a, **k: None)
        log(f"per-file DSP done ({time.time() - t0:.0f}s)")
        # (b) template stage for eligible files
        infos = [sf.info(p) for p in paths]
        elig = [k for k, i in enumerate(infos) if i.samplerate == 16000 and i.channels == 1 and i.frames >= 16000]
        xs = [sf.read(paths[k], dtype="float64")[0] for k in elig]
        with get_context("fork").Pool(jobs, initializer=_init, initargs=(str(bank_path),)) as pool:
            st = pool.map(_stage1, xs, chunksize=1)
        log(f"template stage done ({time.time() - t0:.0f}s), matched {sum(s[3] > 0 for s in st)}/{len(st)}")
        # (c) DL gain refinement
        torch.set_num_threads(max(1, jobs))
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        net = build(cfg["model"], **json.loads(cfg["kw"]))
        net.load_state_dict(torch.load(Path(model_dir) / "weights.pt", map_location="cpu"))
        net.eval()
        for k, (x, (y1, cov, depth, nm, base)) in zip(elig, zip(xs, st)):
            src = tmp / paths[k].name
            if nm == 0 or depth > DSP_ABOVE:
                continue                      # keep the per-file DSP output
            nh = x - y1
            mk = (cov > 0.5).astype(np.float64)
            c = 1.0
            if mk.sum() >= 1600:
                for _ in range(iters):
                    with torch.no_grad():
                        sh = net(torch.from_numpy((x - c * nh)[None].astype(np.float32)))["wave"][0].numpy().astype(np.float64)
                    c_new = _gain_stft(x * mk, sh * mk, nh * mk)
                    converged = abs(c_new - c) < 1e-4 * max(abs(c), 1e-6)
                    c = c_new
                    if converged:
                        break
            yg = x - c * nh
            y = yg if base is None else cov * yg + (1 - cov) * base
            info = sf.info(src)
            peak = float(np.max(np.abs(y)))
            if peak > 0.999:
                y = y * (0.999 / peak)
            sf.write(src, y[:info.frames] if len(y) >= info.frames else np.pad(y, (0, info.frames - len(y))),
                     info.samplerate, subtype=info.subtype)
        for p in paths:
            shutil.copyfile(tmp / p.name, output_dir / p.name)
        log(f"done: {len(paths)} files in {time.time() - t0:.0f}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bank", default="bank/bank_train.npz")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--final_dsp_dir", default="../../FINAL")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    run(a.input, a.output, a.bank, a.model_dir, a.jobs, final_dsp_dir=a.final_dsp_dir)
