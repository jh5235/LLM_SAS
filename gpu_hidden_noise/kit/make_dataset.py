"""Build a VoiceBank+DEMAND-style training set (clean/ + noisy/ + file lists) for the official SOTA repositories
(MP-SENet, SEMamba, PrimeK-Net, CMGAN ...) from

  * the challenge Train split (clean speech + its exact noise, noise = noisy - clean),
  * optional external noise folders (e.g. full NOISEX-92 incl. babble, G. Hu's 100 nonspeech sounds, MUSAN,
    ESC-50 human sounds, DNS noise) -- any sample rate, resampled to 16 kHz,
  * optional external clean speech folders (more speakers; also used as babble talkers),
  * synthetic babble (3-8 talkers that are never the target speaker).

The challenge Validation split is copied unchanged as the validation list, so checkpoint selection uses the real
validation PESQ. Nothing from Validation enters training.

usage:
  python make_dataset.py --data <deep_learning_noise_reduction_challenge> --out dataset \
      [--ext_noise noisex92/ hu_nonspeech/ musan_noise/ ...] [--ext_speech zeroth_korean/ ...] \
      [--n 40000] [--seg 2.0] [--p_ext 0.4] [--p_babble 0.15] [--snr_lo -5 --snr_hi 20] [--seed 0]

Output (16 kHz PCM_16):
  dataset/clean/*.wav, dataset/noisy/*.wav
  dataset/training.txt, dataset/validation.txt      lines "<stem>|"  (MP-SENet / SEMamba style)
  dataset/train/{clean,noisy}, dataset/test/{clean,noisy}   symlinks (CMGAN style)
  dataset/mix_log.csv                                  what went into every mixture (for the report)
"""
import argparse, csv, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
AUDIO = (".wav", ".flac", ".ogg", ".mp3")


def load_resampled(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return x


def list_audio(dirs):
    files = []
    for d in dirs or []:
        files += sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in AUDIO)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext_noise", nargs="*", default=[])
    ap.add_argument("--ext_speech", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seg", type=float, default=2.0)
    ap.add_argument("--p_ext", type=float, default=0.4, help="share of mixtures using external noise")
    ap.add_argument("--p_babble", type=float, default=0.15, help="share of mixtures using synthetic babble")
    ap.add_argument("--p_ext_speech", type=float, default=0.3, help="share of targets taken from external speech")
    ap.add_argument("--snr_lo", type=float, default=-5.0)
    ap.add_argument("--snr_hi", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root, out = Path(a.data), Path(a.out)
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    L = int(a.seg * SR)

    man = pd.read_csv(root / "train" / "samples.csv")
    clean = [sf.read(root / p, dtype="float64")[0] for p in man.clean_path]
    noise = [sf.read(root / q, dtype="float64")[0] - c for q, c in zip(man.noisy_path, clean)]
    spk = man.segment_id.str.slice(0, 10).values
    held = set(sorted(set(spk))[-10:])        # babble talkers of make_pseudo_babble.py: never used as training babble
    snr_grid = man.target_snr_db.values.astype(float)
    ext_noise = [load_resampled(p) for p in list_audio(a.ext_noise)]
    ext_noise = [x for x in ext_noise if len(x) >= SR // 2]
    ext_speech = [load_resampled(p) for p in list_audio(a.ext_speech)]
    ext_speech = [x for x in ext_speech if len(x) >= L]
    print(f"train pairs {len(clean)}, external noise files {len(ext_noise)}, external speech files {len(ext_speech)}")

    def crop(x):
        if len(x) < L:                    # loop short noises (e.g. a 1-s cough) to the segment length
            x = np.tile(x, int(np.ceil(L / len(x))) + 1)
        o = rng.integers(0, len(x) - L + 1)
        return x[o:o + L]

    def speech_segment():
        if ext_speech and rng.random() < a.p_ext_speech:
            k = rng.integers(len(ext_speech)); return crop(ext_speech[k]), f"ext_speech:{k}", "ext"
        i = rng.integers(len(clean)); return crop(clean[i]), man.segment_id[i], spk[i]

    def babble(exclude):
        k = rng.integers(3, 9); b = np.zeros(L)
        cand = np.flatnonzero((spk != exclude) & ~np.isin(spk, list(held)))
        for _ in range(k):
            if ext_speech and rng.random() < 0.5:
                seg = crop(ext_speech[rng.integers(len(ext_speech))])
            else:
                seg = crop(clean[rng.choice(cand)])
            b += seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
        return b, f"babble{k}"

    log = []
    names = []
    for n in range(a.n):
        s, src, who = speech_segment()
        r = rng.random()
        if r < a.p_babble:
            nz, ntag = babble(who)
        elif ext_noise and r < a.p_babble + a.p_ext:
            k = rng.integers(len(ext_noise)); nz, ntag = crop(ext_noise[k]), f"ext_noise:{k}"
        else:
            j = rng.integers(len(noise)); nz, ntag = crop(noise[j]), man.noise_code[j]
        # half the SNRs from the challenge grid (+-2.5 dB), half uniform over a wider range
        snr = rng.choice(snr_grid) + rng.uniform(-2.5, 2.5) if rng.random() < 0.5 else rng.uniform(a.snr_lo, a.snr_hi)
        es, en = np.sum(s ** 2), np.sum(nz ** 2) + 1e-12
        if es < 1e-8:
            continue
        x = s + nz * math.sqrt(es / (en * 10 ** (snr / 10)))
        gain = 10 ** (rng.uniform(-6, 6) / 20)
        peak = np.abs(x).max() * gain
        if peak > 0.99:
            gain *= 0.99 / peak
        stem = f"tr{n:06d}"
        sf.write(out / "clean" / f"{stem}.wav", s * gain, SR, subtype="PCM_16")
        sf.write(out / "noisy" / f"{stem}.wav", x * gain, SR, subtype="PCM_16")
        names.append(stem)
        log.append((stem, src, ntag, round(float(snr), 2)))
        if (n + 1) % 2000 == 0:
            print(f"{n + 1}/{a.n}", flush=True)
    vman = pd.read_csv(root / "validation" / "samples.csv")
    vnames = []
    for r in vman.itertuples():
        stem = "va_" + r.segment_id
        for sub, p in (("clean", r.clean_path), ("noisy", r.noisy_path)):
            dst = out / sub / f"{stem}.wav"
            if not dst.exists():
                x, sr = sf.read(root / p, dtype="float64")
                sf.write(dst, x, sr, subtype="PCM_16")
        vnames.append(stem)
    (out / "training.txt").write_text("".join(f"{s}|\n" for s in names), encoding="utf-8")
    (out / "validation.txt").write_text("".join(f"{s}|\n" for s in vnames), encoding="utf-8")
    for split, lst in (("train", names), ("test", vnames)):          # CMGAN-style folders
        for sub in ("clean", "noisy"):
            d = out / split / sub; d.mkdir(parents=True, exist_ok=True)
            for s in lst:
                link = d / f"{s}.wav"
                if not link.exists():
                    try:
                        os.symlink(os.path.relpath(out / sub / f"{s}.wav", d), link)
                    except OSError:
                        pass
    with open(out / "mix_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stem", "speech", "noise", "snr_db"]); w.writerows(log)
    print(f"done: {len(names)} training mixtures, {len(vnames)} validation pairs -> {out}")


if __name__ == "__main__":
    main()
