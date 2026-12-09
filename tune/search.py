"""2단계: train 캐시로 성형 값을 고르고, validation·unseen 캐시로 확인만 합니다.

  python tune/search.py --train cache/train.npz --check cache/val.npz cache/unseen.npz \
      --out tune_result [--key est] [--workers 16]

순서
  A. 매개변수 좌표 탐색: hp, hp_order, floor_db, cut, depth, shelf_order를 하나씩 바꿔 보며
     train 부분집합(--subset 3이면 3개 중 1개)의 평균 PESQ가 가장 높은 값을 고릅니다. --rounds번 반복.
  B. 대역별 이득(8개 대역) 좌표 탐색: A의 결과 위에 대역마다 ±dB를 더해 봅니다.
  C. train 전체로 기본값 / A / A+B를 다시 재고, 가장 높은 것을 best_params.json에 저장합니다.
  D. --check에 준 세트(validation, unseen)로 기본값 대비 차이를 보여 줍니다. 여기서는 고르지 않습니다.

PESQ는 inference.py와 같은 마무리(클리핑 방지 + 16-bit 양자화) 뒤에 잽니다.
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from shape2 import DEFAULT, EQ_EDGES, FS, finalize, shape

GRID = {
    "hp": [0, 250, 300, 350, 400, 450, 500, 550, 600],
    "hp_order": [2, 4, 6, 8],
    "floor_db": [-10, -15, -20, -25, -30, -40],
    "cut": [500, 550, 600, 625, 650, 700, 750, 800, 900, 1000],
    "depth": [15, 20, 25, 29, 33, 37, 41, 45, 50],
    "shelf_order": [4, 6, 8, 10, 12],
}
EQ_STEPS = [-6, -4, -2, 2, 4, 6]  # 현재 값에 더해 볼 dB

_C, _E = None, None  # 워커가 fork로 물려받는 clean / 모델 출력


def _score(args):
    params, idx = args
    from pesq import pesq
    out = []
    for i in idx:
        c, e = _C[i], _E[i]
        y = finalize(shape(e, params), len(c))
        try:
            out.append(pesq(FS, c.astype(np.float64), y, "wb"))
        except Exception:
            out.append(np.nan)
    return out


class Scorer:
    def __init__(self, cache, key, workers):
        global _C, _E
        z = np.load(cache, allow_pickle=True)
        if key not in z:
            raise SystemExit(f"{cache}에 '{key}'가 없습니다 (있는 키: {list(z.keys())})")
        _C, _E = list(z["clean"]), list(z[key])
        self.n = len(_C)
        self.pool = mp.get_context("fork").Pool(workers)
        self.workers = workers

    def per_file(self, params, idx=None):
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        chunks = [c for c in np.array_split(idx, self.workers * 4) if len(c)]
        res = self.pool.map(_score, [(params, c.tolist()) for c in chunks])
        return np.array([v for r in res for v in r])

    def mean(self, params, idx=None):
        return float(np.nanmean(self.per_file(params, idx)))

    def close(self):
        self.pool.close(); self.pool.join()


def fmt(p):
    s = ", ".join(f"{k}={p[k]}" for k in GRID)
    if p.get("eq_db") is not None:
        s += ", eq_db=[" + " ".join(f"{g:+g}" for g in p["eq_db"]) + "]"
    return s


def coord_param(sc, start, idx, rounds, min_gain, log):
    best = dict(start); best_v = sc.mean(best, idx)
    log(f"[A] 시작 {best_v:.4f}  {fmt(best)}")
    for r in range(rounds):
        changed = False
        for k, vals in GRID.items():
            for v in vals:
                if v == best[k]:
                    continue
                if k == "hp_order" and not best["hp"]:
                    continue
                if k in ("depth", "shelf_order") and not best["cut"]:
                    continue
                cand = dict(best); cand[k] = v
                s = sc.mean(cand, idx)
                if s > best_v + min_gain:
                    best, best_v, changed = cand, s, True
                    log(f"[A] r{r + 1} {k}={v} -> {s:.4f}")
        if not changed:
            break
    log(f"[A] 결과 {best_v:.4f}  {fmt(best)}")
    return best, best_v


def coord_eq(sc, start, idx, rounds, min_gain, log):
    best = dict(start); best["eq_db"] = [0.0] * (len(EQ_EDGES) - 1)
    best_v = sc.mean(best, idx)
    log(f"[B] 시작 {best_v:.4f}")
    for r in range(rounds):
        changed = False
        for b in range(len(best["eq_db"])):
            for step in EQ_STEPS:
                g = best["eq_db"][b] + step
                if abs(g) > 12:
                    continue
                cand = dict(best); cand["eq_db"] = list(best["eq_db"]); cand["eq_db"][b] = g
                s = sc.mean(cand, idx)
                if s > best_v + min_gain:
                    best, best_v, changed = cand, s, True
                    log(f"[B] r{r + 1} 대역 {EQ_EDGES[b]}-{EQ_EDGES[b + 1]} Hz {g:+g} dB -> {s:.4f}")
        if not changed:
            break
    log(f"[B] 결과 {best_v:.4f}  {fmt(best)}")
    return best, best_v


def paired(base, new):
    d = new - base
    d = d[~np.isnan(d)]
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d)), int((d > 0).sum()), len(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="고르는 데 쓰는 캐시 (train)")
    p.add_argument("--check", nargs="*", default=[], help="확인만 하는 캐시 (validation, unseen)")
    p.add_argument("--key", default="est", help="est 또는 est_tta")
    p.add_argument("--out", default="tune_result")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--subset", type=int, default=3, help="탐색 때 N개 중 1개 파일만 사용 (1=전부)")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--min_gain", type=float, default=0.001, help="이보다 적게 오르면 바꾸지 않음")
    p.add_argument("--no_eq", action="store_true", help="B단계(대역별 이득) 생략")
    a = p.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"설정: {vars(a)}")
    sc = Scorer(a.train, a.key, a.workers)
    idx = np.arange(sc.n)[::a.subset]
    log(f"train {sc.n}개, 탐색용 {len(idx)}개")

    default = dict(DEFAULT)
    pa, _ = coord_param(sc, default, idx, a.rounds, a.min_gain, log)
    cands = {"default": default, "A": pa}
    if not a.no_eq:
        pb, _ = coord_eq(sc, pa, idx, a.rounds, a.min_gain, log)
        cands["A+B"] = pb

    log("[C] train 전체로 다시 채점")
    full = {k: sc.per_file(v) for k, v in cands.items()}
    for k, v in full.items():
        m, ci, nb, n = paired(full["default"], v)
        log(f"  {k:8s} {np.nanmean(v):.4f}  (기본 대비 {m:+.4f} ± {ci:.4f}, 나아진 파일 {nb}/{n})")
    best_k = max(full, key=lambda k: np.nanmean(full[k]))
    sc.close()

    result = {"chosen": best_k, "params": cands[best_k], "key": a.key,
              "train": {k: float(np.nanmean(v)) for k, v in full.items()},
              "candidates": cands, "check": {}}

    for path in a.check:
        cs = Scorer(path, a.key, a.workers)
        name = Path(path).stem
        res = {k: cs.per_file(v) for k, v in cands.items()}
        cs.close()
        result["check"][name] = {}
        log(f"[D] {name} ({cs.n}개)")
        for k, v in res.items():
            m, ci, nb, n = paired(res["default"], v)
            result["check"][name][k] = dict(pesq=float(np.nanmean(v)), diff=float(m), ci95=float(ci),
                                            better=nb, n=n)
            log(f"  {k:8s} {np.nanmean(v):.4f}  (기본 대비 {m:+.4f} ± {ci:.4f}, 나아진 파일 {nb}/{n})")

    with open(out / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    log(f"선택: {best_k} -> {out / 'best_params.json'}")
    log("주의: --check 세트에서도 (기본 대비 차이 - ± 값) > 0 일 때만 제출에 쓰세요.")


if __name__ == "__main__":
    main()
