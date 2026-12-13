"""마지막 확인 전용 'fresh' 세트 (어떤 선택에도 쓰지 않고, 최종 후보를 고른 뒤 한 번만 잼).

  python build_fresh.py --out ../08_ens/data/fresh1 --n 400 --seed 7

- 음성: Zeroth Korean **test** 화자 (학습·고르기·Validation·unseen 어디에도 없는 화자)
- 잡음: DNS-Noise, WHAM! 중 확장 혼합(ext1)에 쓰지 않은 클립만
- SNR: 0/5/10/15 dB 같은 비율, 혼합 규칙은 과제와 같음 (음성 피크 0.8, 전체 구간 SNR, 피크 0.98 제한)
"""
import argparse, csv, glob, random
from pathlib import Path
import numpy as np
import soundfile as sf
from build_ext import EXT, ROOT, FS, L, to16k, parquet_audio, crop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rng = random.Random(a.seed); nrng = np.random.default_rng(a.seed)
    out = Path(a.out); (out / "clean").mkdir(parents=True, exist_ok=True); (out / "noisy").mkdir(exist_ok=True)
    used = {r["noise_code"] for r in csv.DictReader(open(ROOT / "08_ens/data/ext1/samples.csv", encoding="utf-8"))}
    D = EXT / "dl_hf"
    pools = {}
    for tag, pat in [("dns", "/DNS-Noise/noise/*.parquet"), ("wham", "/wham/data/*.parquet")]:
        files = sorted(glob.glob(glob.escape(str(D)) + pat))
        rng.shuffle(files)
        v = [(k, x) for k, x in parquet_audio(files[:3], tag) if k not in used]  # 일부 샤드만 읽고 ext1에 쓴 클립은 뺌
        pools[tag] = rng.sample(v, min(len(v), 400))
        print(f"잡음 {tag}: 후보 {len(v)}개 (ext1과 겹침 제외)", flush=True)
    zer = sorted(glob.glob(glob.escape(str(EXT)) + "/zeroth/test/*.flac"))
    print("Zeroth test 파일", len(zer), "화자", len({Path(f).name.split('_')[0] for f in zer}))
    rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
    rows = []
    for i in range(a.n):
        snr = [0.0, 5.0, 10.0, 15.0][i % 4]
        src = ["dns", "wham"][(i // 4) % 2]
        for _ in range(50):
            f = rng.choice(zer); spk = "z" + Path(f).name.split("_")[0]
            s, sr = sf.read(f, dtype="float32"); s = to16k(s, sr)
            if len(s) < L // 2:
                continue
            s = crop(s, rng)
            code, nz = rng.choice(pools[src]); d = crop(nz, rng)
            if rms(s) > 5e-3 and rms(d) > 1e-4:
                break
        s = s * (0.8 / (np.abs(s).max() + 1e-8))
        g = rms(s) / ((rms(d) + 1e-8) * 10 ** (snr / 20))
        y = s + g * d
        k = min(1.0, 0.98 / (np.abs(y).max() + 1e-8)); y, s = y * k, s * k
        sid = f"{spk}_fresh{a.seed}_{i:05d}"
        sf.write(out / "clean" / f"{sid}.wav", s, FS, subtype="FLOAT")
        sf.write(out / "noisy" / f"{sid}_noisy.wav", y, FS, subtype="FLOAT")
        rows.append(dict(segment_id=sid, noise_code=code, noise_source=src, target_snr_db=snr))
    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료 {len(rows)}개 -> {out}, 화자 {len({r['segment_id'].split('_')[0] for r in rows})}명")


if __name__ == "__main__":
    main()
