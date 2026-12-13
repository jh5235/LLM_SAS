"""추론 (통합판): 5차 템플릿 결합 + GAP TTA + 템플릿 뺀 신호에 GAP 재적용 + 파일 안 반복 잡음 자기 템플릿.

  python inference_max.py --input input --output output [--config max_config.json] [--jobs 8] [--routes routes.csv]

입력 Noisy 파일 하나와 제출물에 들어 있는 가중치·템플릿만 읽습니다(다른 평가 파일이나 Clean은 읽지 않음).
그룹별로 쓸 레시피와 TTA는 --config JSON에 있습니다(tune_max.py가 만듦). 설정 파일이 없으면 5차와 같은 출력입니다.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from max import core  # noqa: E402

FS = 16000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="input")
    p.add_argument("--output", default="output")
    p.add_argument("--config", default=str(HERE / "max_config.json"))
    p.add_argument("--params", default=str(HERE / "tune" / "best_params.json"), help="4차 성형 값")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="템플릿 매칭 프로세스 수")
    p.add_argument("--batch", type=int, default=8, help="GPU 배치 (계산만 묶음, 파일끼리 정보 공유 없음)")
    p.add_argument("--chunk", type=int, default=64, help="메모리 절약: 이 개수씩 나눠 처리")
    p.add_argument("--routes", default=None, help="파일별 그룹·레시피 기록 CSV (선택)")
    p.add_argument("--no_pf", action="store_true", help="PESQ 후처리망을 끈다 (비교용, = 6차 설정 + flip)")
    a = p.parse_args()

    import torch
    from tune.shape2 import load_params
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8")) if Path(a.config).exists() else core.DEFAULT_CONFIG
    need = core.needs_for(cfg)
    P = load_params(a.params)
    files = sorted(Path(a.input).glob("*.wav"))
    if not files:
        raise SystemExit(f"{a.input}에 WAV가 없습니다")
    os.makedirs(a.output, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"설정: {a.config if Path(a.config).exists() else '(기본 = 5차)'}  장치: {device}  필요 성분: {sorted(need)}")
    gap, conf, mp = core.load_engine(device, a.batch, cfg.get("tta"), need)
    ens = core.load_ens(cfg, gap, device, a.batch, need, P)
    pf, pf_apply = None, set()
    if cfg.get("pesq_pf") and not a.no_pf:   # 최종 제출본: 딥러닝 출력 위 PESQ 후처리망
        from max.pesqpf import PesqPostFilter
        c = cfg["pesq_pf"]
        pf = PesqPostFilter(c["models"], HERE, device, c.get("dewavlm"))
        pf_apply = set(c.get("apply", ["dl", "gap_yg"]))
        print(f"PESQ 후처리망 {len(c['models'])}개 평균 (레시피 {sorted(pf_apply)})")

    rows = []
    ctx = get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(a.jobs, initializer=core.pool_init, initargs=(str(core.H.BANK), cfg.get("template", True), "self" in need)) as pool:
        for i in range(0, len(files), a.chunk):
            chunk = files[i:i + a.chunk]
            xs = []
            for f in chunk:
                x, fs = sf.read(f, dtype="float64")
                assert fs == FS and x.ndim == 1, f"16 kHz 모노가 아닙니다: {f}"
                xs.append(x)
            st = pool.map(core.cpu_stage, xs, chunksize=1)
            C = core.compute(xs, st, gap, conf, mp, need, ens=ens)
            outs = []
            for f, c in zip(chunk, C):
                g = core.group_of(c)
                R = core.recipes(c, P)
                name = cfg["routes"].get(g, "cur")
                if name not in R:   # 이 파일에서 그 레시피를 만들 수 없으면 5차와 같은 출력
                    name = "cur"
                outs.append((f, c, g, name, core.finalize(R[name], len(c["x"]))))
            if pf is not None:
                idx = [k for k, o in enumerate(outs) if o[3] in pf_apply]
                if idx:
                    # 학습 때와 같은 입력: 16-bit로 저장된 기존 출력과 같은 값
                    ys = pf([np.round(outs[k][4] * 32767) / 32767 for k in idx], [outs[k][1]["x"] for k in idx])
                    for k, y in zip(idx, ys):
                        o = outs[k]; outs[k] = (o[0], o[1], o[2], o[3] + "+pf", core.finalize(y, len(o[1]["x"])))
            for f, c, g, name, y in outs:
                sf.write(os.path.join(a.output, f.name), y, FS, subtype="PCM_16")
                res = c["res"]
                rows.append(dict(file=f.name, group=g, recipe=name,
                                 codes="" if res is None else " ".join(sorted(set(res[3]))),
                                 depth="" if res is None else f"{res[2]:.3f}",
                                 coverage="" if res is None else f"{float(res[1].mean()):.3f}",
                                 self_lags=" ".join(map(str, c.get("L", [])))))
            print(f"\r{min(i + a.chunk, len(files))}/{len(files)}", end="", flush=True)
    print()
    if a.routes:
        with open(a.routes, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(files)}개 처리 완료 -> {a.output}")
    print("그룹별:", dict(Counter(r["group"] for r in rows)))
    print("레시피별:", dict(Counter(r["recipe"] for r in rows)))


if __name__ == "__main__":
    main()
