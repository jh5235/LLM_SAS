"""babble 보강 혼합 세트 (가장 약한 잡음 조건 보강용).

  python build_babble.py --out ../08_ens/data/extb --n 3000 --seed 3

- 목표 음성: Zeroth train 70% + 과제 train clean 30% (build_ext.py와 같음)
- 잡음: Zeroth train 화자 3~6명의 발화를 같은 세기로 겹친 babble (목표 화자와 다른 화자)
  평가 세트 babble(과제 화자)과 화자가 겹치지 않음. Zeroth test 화자(fresh1)는 쓰지 않음.
- 혼합 규칙·SNR 분포: build_ext.py와 같음
"""
import argparse, csv, glob, random, re
from pathlib import Path
import numpy as np
import soundfile as sf
from build_ext import EXT, CH, FS, L, to16k, crop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed)
    out = Path(a.out); (out / "clean").mkdir(parents=True, exist_ok=True); (out / "noisy").mkdir(exist_ok=True)
    zer = sorted(glob.glob(glob.escape(str(EXT)) + "/zeroth/train/*.flac"))
    by = {}
    for f in zer:
        by.setdefault(Path(f).name.split("_")[0], []).append(f)
    spks = sorted(by)
    chs = sorted(glob.glob(glob.escape(str(CH)) + "/clean/*.wav"))
    rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
    snrs, sw = [0.0, 5.0, 10.0, 15.0], np.array([117, 298, 429, 452], float); sw /= sw.sum()
    cache = {}

    def read(f):
        if f not in cache:
            s, sr = sf.read(f, dtype="float32"); cache[f] = to16k(s, sr)
            if len(cache) > 3000:
                cache.pop(next(iter(cache)))
        return cache[f]

    rows = []
    for i in range(a.n):
        for _ in range(50):
            if rng.random() < 0.7:
                f = rng.choice(zer); tsp = Path(f).name.split("_")[0]; spk = "z" + tsp
            else:
                f = rng.choice(chs); tsp = None; spk = re.match(r"(speaker\d+)", Path(f).name).group(1)
            s = read(f)
            if len(s) < L // 2:
                continue
            s = crop(s, rng)
            k = rng.randint(3, 6)
            others = rng.sample([x for x in spks if x != tsp], k)
            d = np.zeros(L, np.float32)
            for o in others:
                u = crop(read(rng.choice(by[o])), rng)
                if rms(u) > 1e-4:
                    d += u / rms(u)
            if rms(s) > 5e-3 and rms(d) > 1e-4:
                break
        s = s * (0.8 / (np.abs(s).max() + 1e-8))
        snr = float(nrng.choice(snrs, p=sw))
        g = rms(s) / ((rms(d) + 1e-8) * 10 ** (snr / 20))
        y = s + g * d
        kk = min(1.0, 0.98 / (np.abs(y).max() + 1e-8)); y, s = y * kk, s * kk
        sid = f"{spk}_extb{a.seed}_{i:05d}"
        sf.write(out / "clean" / f"{sid}.wav", s, FS, subtype="FLOAT")
        sf.write(out / "noisy" / f"{sid}_noisy.wav", y, FS, subtype="FLOAT")
        rows.append(dict(segment_id=sid, noise_code=f"babble/{i:05d}", noise_source="babble", target_snr_db=snr))
        if i % 500 == 0:
            print(i, flush=True)
    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료 {len(rows)}개 -> {out}")


if __name__ == "__main__":
    main()
