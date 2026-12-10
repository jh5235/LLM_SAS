"""추론 (템플릿 결합판): 학습셋 잡음 템플릿 차감 + 딥러닝(GAP Predictor, Conformer) + PESQ 성형.

  python inference_hybrid.py --input input --output output [--jobs 4] [--routes routes.csv]

입력 Noisy 파일 하나와 제출물에 들어 있는 가중치·템플릿만 읽습니다(다른 평가 파일이나 Clean은 읽지 않음).

파일마다:
  1. 템플릿 매칭: hybrid/bank/의 잡음 템플릿(과제 train 1,296쌍의 noisy − clean, 잡음 종류별로 정렬·연결)과
     백색화 상호상관으로 정렬하고, 시간-주파수 빈 단위 상쇄 깊이로 일치 여부를 판단해 시간 영역에서 뺍니다.
  2. 일치하는 템플릿이 없으면 → 딥러닝만: GAP Predictor + 성형 (inference.py와 같은 출력).
  3. 일치하면 → 작은 Conformer로 음성을 추정해 템플릿 이득을 STFT 가중 최소자승으로 다시 맞춥니다(수렴까지, 최대 16회).
     - Nonspeech 템플릿, 정확 일치: 템플릿 차감 결과 (일부 구간만 덮이면 나머지는 신호 처리 결과로 채움)
     - Nonspeech 템플릿, 근사 일치(상쇄 깊이 > 0.13): 차감 결과에 파일별 신호 처리 추가
     - NOISEX-92 템플릿, 정확 일치: 차감 결과 + 1차 성형
     - NOISEX-92 템플릿, 일부 구간만 일치: 덮인 구간 = 차감 결과 + 1차 성형, 나머지 = GAP + 성형
     - NOISEX-92 템플릿, 근사 일치: 템플릿을 믿지 않고 GAP + 성형
"""
import os
# 템플릿 매칭은 여러 프로세스로 돌리므로 수치 라이브러리 스레드는 1개로 둔다 (numpy를 불러오기 전에 설정).
# 딥러닝 추론 스레드는 아래에서 torch.set_num_threads로 따로 정한다.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "hybrid"))
from inference import load_model as load_gap  # noqa: E402
from tune.shape2 import load_params, shape as shape_gap  # noqa: E402
from shaping import shape as shape_tmpl  # noqa: E402  (1차 성형: 고역통과 + 선반 + 게이트)

FS = 16000
BANK = HERE / "hybrid" / "bank" / "noise_bank_train.npz"   # noise_bank_train_part*.npz 를 읽음
DSP_ABOVE = 0.13      # 이 값보다 상쇄 깊이가 크면 '근사 일치'
FULL_THR = 0.98       # 덮인 비율이 이 값 이상이면 '전체 일치'
_BANK = None


def _init(bank):
    global _BANK
    from nr_ref.refnoise import load_bank
    _BANK = load_bank(bank)


def _is_nonspeech(code):
    return len(code) == 4 and code[0] == "N" and code[1:].isdigit()


def _match(x):
    """반환: (y1, cov, depth, codes, base) 또는 None(일치 없음)."""
    from matcher import cancel2
    from nr_ref.pipeline import enhance_signal, REF
    try:
        y1, cov, matches = cancel2(x.astype(np.float64), _BANK, allow_tonal=False)
    except Exception:
        return None
    if not matches:
        return None
    depth = max(m[6] for m in matches)
    codes = [_BANK[m[0]][0] for m in matches]
    base = None
    if depth <= DSP_ABOVE and cov.mean() < FULL_THR:
        nref = dict(REF["noise_prior"], wave=x - y1, mask=cov > 0.999)
        base = enhance_signal(x, noise_ref=nref)
    return y1, cov, depth, codes, base


def _stft(z, n=512, h=128):
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, (n // 2, n // 2)), n)[::h] * w
    return np.fft.rfft(fr, axis=-1)


def _gain_stft(xx, sh, nn):
    X, Sh, Nn = _stft(xx), _stft(sh), _stft(nn)
    w = 1.0 / (np.abs(Sh) ** 2 + 1e-3 * np.mean(np.abs(Nn) ** 2) + 1e-12)
    return np.sum(w * np.real((X - Sh) * np.conj(Nn))) / (np.sum(w * np.abs(Nn) ** 2) + 1e-20)


def load_conformer():
    import json
    from models import build
    wd = HERE / "hybrid" / "weights"
    cfg = json.loads((wd / "config.json").read_text())
    net = build(cfg["model"], **json.loads(cfg["kw"]))
    sd = torch.load(wd / "weights.pt", map_location="cpu")
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="input")
    p.add_argument("--output", default="output")
    p.add_argument("--ckpt", default=str(HERE / "weights" / "Predictor.pt"))
    p.add_argument("--params", default=str(HERE / "tune" / "best_params.json"))
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="템플릿 매칭 프로세스 수")
    p.add_argument("--routes", default=None, help="파일별 처리 경로를 기록할 CSV (선택)")
    a = p.parse_args()

    files = sorted(Path(a.input).glob("*.wav"))
    if not files:
        raise SystemExit(f"{a.input}에 WAV가 없습니다")
    os.makedirs(a.output, exist_ok=True)
    xs = []
    for f in files:
        x, fs = sf.read(f, dtype="float32")
        assert fs == FS and x.ndim == 1, f"16 kHz 모노가 아닙니다: {f}"
        xs.append(x)

    # 1) 템플릿 매칭 (CPU 병렬)
    with get_context("fork" if hasattr(os, "fork") else "spawn").Pool(
            a.jobs, initializer=_init, initargs=(str(BANK),)) as pool:
        st = pool.map(_match, [x.astype(np.float64) for x in xs], chunksize=1)
    print(f"[1/2] 템플릿 매칭: {sum(s is not None for s in st)}/{len(files)}개 일치", flush=True)

    # 2) 파일별 처리
    from nr_ref.pipeline import enhance_signal
    params = load_params(a.params)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)
    gap = load_gap(a.ckpt, device)
    conf = load_conformer()

    def gap_shaped(x):
        with torch.no_grad():
            y = gap(torch.from_numpy(np.asarray(x, np.float32))[None].to(device), sr=FS)[0].float().cpu().numpy()
        return shape_gap(y.astype(np.float64), params)

    def speech(z):
        with torch.no_grad():
            return conf(torch.from_numpy(np.asarray(z, np.float32)[None]))["wave"][0].numpy().astype(np.float64)

    rows = []
    for f, x32, res in zip(files, xs, st):
        x = x32.astype(np.float64)
        c, depth, codes, cov_mean = 1.0, np.nan, [], 0.0
        if res is None:
            route, y = "dl_only", gap_shaped(x)
        else:
            y1, cov, depth, codes, base = res
            cov_mean = float(cov.mean())
            noisex = any(not _is_nonspeech(cd) for cd in codes)
            if depth > DSP_ABOVE and noisex:
                route, y = "noisex_approx->dl", gap_shaped(x)
            else:
                nh = x - y1
                mk = (cov > 0.5).astype(np.float64)
                if mk.sum() >= 1600:
                    for _ in range(16):
                        c_new = _gain_stft(x * mk, speech(x - c * nh) * mk, nh * mk)
                        done = abs(c_new - c) < 1e-4 * max(abs(c), 1e-6)
                        c = c_new
                        if done:
                            break
                yg = x - c * nh
                if depth > DSP_ABOVE:
                    route, y = "nonspeech_approx", enhance_signal(yg)
                elif noisex and base is not None:
                    route, y = "noisex_partial", shape_tmpl(cov * yg) + (1 - cov) * gap_shaped(x)
                elif noisex:
                    route, y = "noisex_exact", shape_tmpl(yg)
                else:
                    route = "nonspeech_partial" if base is not None else "nonspeech_exact"
                    y = yg if base is None else cov * yg + (1 - cov) * base
        y = np.nan_to_num(np.asarray(y, np.float64))
        y = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
        y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))  # 클리핑 방지
        sf.write(os.path.join(a.output, f.name), y, FS, subtype="PCM_16")
        rows.append(dict(file=f.name, route=route, codes=" ".join(sorted(set(codes))),
                         depth=f"{depth:.3f}", coverage=f"{cov_mean:.3f}", gain=f"{c:.4f}"))
    if a.routes:
        with open(a.routes, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(f"[2/2] {len(files)}개 처리 완료 -> {a.output}  경로별: {dict(Counter(r['route'] for r in rows))}")


if __name__ == "__main__":
    main()
