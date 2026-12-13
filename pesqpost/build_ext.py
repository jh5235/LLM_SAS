"""후처리망 학습용 추가 혼합 세트를 만듭니다 (과제 혼합 규칙: 음성 피크 0.8, 전체 구간 SNR, 피크 0.98 제한).

  python build_ext.py --out ../08_ens/data/ext1 --n 8000 --seed 1

- 음성: Zeroth Korean train (화자 ~100명) 70% + 과제 train clean 30% (3초 자르기, 무음 제외)
- 잡음: MUSAN noise, DEMAND(16k), WHAM!, DNS-Noise 일부, CHiME-3 배경(CH1), 과제 train 잡음(noisy - clean)
  평가 세트와 겹치지 않게: ESC-50(unknown), noise_holdout(unseen) 은 쓰지 않음.
- SNR: 과제 train 분포 {0:117, 5:298, 10:429, 15:452} 비율로 추출
- 저장: <out>/clean, <out>/noisy, <out>/samples.csv (noise_code = 출처/파일, 잡음 파일 단위로 고르기 세트를 뺄 수 있게)
"""
import argparse, csv, glob, io, random, re
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "06_predictor_finetune/data/external"
CH = ROOT / "06_predictor_finetune/data/challenge/train"
FS, L = 16000, 48000


def to16k(x, sr):
    if x.ndim > 1:
        x = x[:, 0]
    if sr != FS:
        import soxr
        x = soxr.resample(x, sr, FS)
    return x.astype(np.float32)


def parquet_audio(files, tag, max_items=None, rng=None):
    import pyarrow.parquet as pq
    out = []
    for f in files:
        try:
            t = pq.read_table(f)
        except Exception as e:
            print("건너뜀", f, e); continue
        col = None
        for name in t.column_names:
            ty = str(t.schema.field(name).type)
            if "bytes" in ty or ty == "binary":
                col = name; break
        if col is None:
            print("오디오 열 없음", f, t.schema); continue
        rows = t.column(col).to_pylist()
        idn = t.column("id").to_pylist() if "id" in t.column_names else None
        nm = t.column("name").to_pylist() if "name" in t.column_names else None
        for i, r in enumerate(rows):
            if isinstance(r, (bytes, bytearray)):
                r = {"bytes": r, "path": nm[i] if nm else None}
            if not r or not r.get("bytes"):
                continue
            if tag == "demand" and r.get("path") and "ch01" not in r["path"] and "ch09" not in r["path"]:
                continue  # DEMAND: 16채널 중 2채널만 (같은 장면 중복 줄이기)
            try:
                x, sr = sf.read(io.BytesIO(r["bytes"]), dtype="float32")
            except Exception:
                continue
            x = to16k(x, sr)
            if len(x) < FS:
                continue
            key = (idn[i] if idn else None) or r.get("path") or f"{Path(f).stem}_{i}"
            out.append((f"{tag}/{str(key).replace('/', '_').rsplit('.', 1)[0]}", x))
    if max_items and len(out) > max_items:
        rng = rng or random.Random(0)
        out = rng.sample(out, max_items)
    return out


def wav_files(files, tag):
    out = []
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        x = to16k(x, sr)
        if len(x) >= FS:
            out.append((f"{tag}/{Path(f).stem}", x))
    return out


def crop(x, rng):
    if len(x) < L:
        x = np.tile(x, int(np.ceil(L / len(x))))
    i = rng.randrange(0, len(x) - L + 1)
    return x[i:i + L]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--zeroth_ratio", type=float, default=0.7)
    a = p.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out); (out / "clean").mkdir(parents=True, exist_ok=True); (out / "noisy").mkdir(exist_ok=True)

    # ---- 잡음 풀 (출처별로 고르게 뽑음) ----
    D = EXT / "dl_hf"
    pools = {
        "musan": wav_files(sorted(glob.glob(glob.escape(str(EXT)) + "/musan/noise/**/*.wav", recursive=True)), "musan"),
        "demand": parquet_audio(sorted(glob.glob(glob.escape(str(D)) + "/demand/data/*.parquet")), "demand"),
        "wham": parquet_audio(sorted(glob.glob(glob.escape(str(D)) + "/wham/data/*.parquet")), "wham", 3000, rng),
        "dns": parquet_audio(sorted(glob.glob(glob.escape(str(D)) + "/DNS-Noise/noise/*.parquet")), "dns", 3000, rng),
        "chime3": wav_files(sorted(glob.glob(glob.escape(str(D)) + "/chime3-background-noise/**/*.CH1.wav", recursive=True)), "chime3"),
    }
    # 과제 train 잡음 (noisy - clean)
    ch = []
    for r in csv.DictReader(open(CH / "samples.csv", encoding="utf-8-sig")):
        c, _ = sf.read(CH.parent / r["clean_path"], dtype="float32")
        x, _ = sf.read(CH.parent / r["noisy_path"], dtype="float32")
        ch.append((f"task/{r['noise_code']}", x - c[:len(x)]))
    pools["task"] = ch
    pools = {k: v for k, v in pools.items() if v}
    weights = {"musan": 1.0, "demand": 1.0, "wham": 1.0, "dns": 1.5, "chime3": 0.5, "task": 1.0}
    for k, v in pools.items():
        print(f"잡음 {k}: {len(v)}개", flush=True)
    names_p = list(pools); wp = np.array([weights.get(k, 1.0) for k in names_p]); wp /= wp.sum()

    # ---- 음성 ----
    zer = sorted(glob.glob(glob.escape(str(EXT)) + "/zeroth/train/*.flac"))
    chs = sorted(glob.glob(glob.escape(str(CH)) + "/clean/*.wav"))
    snrs, sw = [0.0, 5.0, 10.0, 15.0], np.array([117, 298, 429, 452], float); sw /= sw.sum()
    nrng = np.random.default_rng(a.seed)
    rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
    rows = []
    for i in range(a.n):
        for _ in range(50):
            if rng.random() < a.zeroth_ratio:
                f = rng.choice(zer); spk = "z" + Path(f).name.split("_")[0]
            else:
                f = rng.choice(chs); spk = re.match(r"(speaker\d+)", Path(f).name).group(1)
            s, sr = sf.read(f, dtype="float32"); s = to16k(s, sr)
            if len(s) < L // 2:
                continue
            s = crop(s, rng)
            src = names_p[int(nrng.choice(len(names_p), p=wp))]
            code, nz = rng.choice(pools[src])
            d = crop(nz, rng)
            if rms(s) > 5e-3 and rms(d) > 1e-4:
                break
        s = s * (0.8 / (np.abs(s).max() + 1e-8))
        snr = float(nrng.choice(snrs, p=sw))
        g = rms(s) / ((rms(d) + 1e-8) * 10 ** (snr / 20))
        y = s + g * d
        k = min(1.0, 0.98 / (np.abs(y).max() + 1e-8))
        y, s = y * k, s * k
        sid = f"{spk}_ext{a.seed}_{i:05d}"
        sf.write(out / "clean" / f"{sid}.wav", s, FS, subtype="FLOAT")
        sf.write(out / "noisy" / f"{sid}_noisy.wav", y, FS, subtype="FLOAT")
        rows.append(dict(segment_id=sid, noise_code=code, noise_source=src, target_snr_db=snr))
        if i % 1000 == 0:
            print(i, flush=True)
    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"완료 {len(rows)}개 -> {out}")


if __name__ == "__main__":
    main()
