"""채점: python evaluation/eval_pesq.py <clean 폴더> <출력 폴더> [결과.csv]
출력 파일명의 '_noisy'를 지운 이름으로 clean을 찾는다. PESQ-WB(pesq 패키지), SNR = 10·log10(Σc² / Σ(c−y)²)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def one(pair):
    from pesq import pesq
    c, e = pair
    n = min(len(c), len(e))
    c, e = c[:n], e[:n]
    return pesq(16000, c, e, "wb"), 10 * np.log10(np.sum(c ** 2) / (np.sum((c - e) ** 2) + 1e-12))


if __name__ == "__main__":
    clean, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(out.glob("*.wav"))
    pairs = [(sf.read(clean / f.name.replace("_noisy", ""))[0], sf.read(f)[0]) for f in files]
    with ProcessPoolExecutor(8) as ex:
        r = np.array(list(ex.map(one, pairs)))
    print(f"{out}: {len(files)}개  PESQ-WB {r[:, 0].mean():.4f}  SNR {r[:, 1].mean():.2f} dB")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            f.write("file,pesq_wb,snr_db\n")
            f.writelines(f"{p.name},{a:.4f},{b:.3f}\n" for p, (a, b) in zip(files, r))
