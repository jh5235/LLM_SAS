"""통합 파이프라인의 성분 계산과 후보 조합(레시피).

파일마다 성분을 계산합니다(입력 Noisy 파일 하나 + 제출물의 가중치·템플릿만 사용).
  CPU : 템플릿 매칭(5차와 같음), 템플릿이 없을 때 파일 안 반복 검출(1차 챌린지 검출기)
  GPU : g0   = GAP(x)            (TTA 설정 적용)
        mp   = MP-SENet B_shaped(x)            (선택)
        yg   = x - c·n̂           (템플릿 차감, c = Conformer 음성 추정으로 STFT 가중 최소자승, 5차와 같음)
        yg_gg= x - c'·n̂          (c' = GAP 음성 추정으로 같은 최소자승, 선택)
        g_yg = GAP(yg)           템플릿을 뺀 신호에 GAP를 한 번 더
        ys   = 파일 안 반복 잡음 차감 (자기 템플릿, 음성 추정 = g0),  g_s = GAP(ys)
        ys2  = 같은 차감을 음성 추정 g_s로 한 번 더, g_s2 = GAP(ys2)  (선택)

그룹(경로)은 5차 inference_hybrid.py와 같고, 템플릿이 없는 파일은 반복 검출 여부로 둘로 나눕니다.
  dl_only, dl_only_rep, nonspeech_exact, nonspeech_partial, nonspeech_approx,
  noisex_exact, noisex_partial, noisex_approx
레시피 'cur'는 5차 출력과 같습니다(TTA를 끄면 똑같음). 그룹마다 고를 레시피는 max_config.json에 적습니다.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "hybrid"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import inference_hybrid as H  # noqa: E402  (5차: 매칭·경로·이득 보정 함수)
from tune.shape2 import shape as shape_gap  # noqa: E402  (4차 성형)
from shaping import shape as shape_tmpl  # noqa: E402  (1차 성형: 고역통과 + 선반 + 게이트)

GROUPS = ["dl_only", "dl_only_rep", "nonspeech_exact", "nonspeech_partial", "nonspeech_approx",
          "noisex_exact", "noisex_partial", "noisex_approx"]


# ---------------------------------------------------------------- CPU 단계 (프로세스 풀)
_USE = dict(tmpl=True, self=True)


def pool_init(bank, use_tmpl, use_self):
    _USE.update(tmpl=use_tmpl, self=use_self)
    if use_tmpl:
        H._init(bank)


def cpu_stage(x):
    """반환 (res, lags). res = 5차 _match 결과(없으면 None), lags = 파일 안 반복 지연 후보."""
    x = np.asarray(x, np.float64)
    res = H._match(x) if _USE["tmpl"] else None
    lags = []
    if res is None and _USE["self"]:
        from max.selftmpl import detect_lags
        try:
            lags = detect_lags(x)
        except Exception:
            lags = []
    return res, lags


def route_of(res):
    if res is None:
        return "dl_only"
    _, _, depth, codes, base = res
    noisex = any(not H._is_nonspeech(cd) for cd in codes)
    if depth > H.DSP_ABOVE:
        return "noisex_approx" if noisex else "nonspeech_approx"
    if noisex:
        return "noisex_partial" if base is not None else "noisex_exact"
    return "nonspeech_partial" if base is not None else "nonspeech_exact"


# ---------------------------------------------------------------- 이득 보정
def refine_gain(x, nh, cov, speech_fn, iters=16):
    """5차와 같은 반복: c <- argmin STFT 가중 오차, 음성 추정 = speech_fn(x - c·nh)."""
    mk = (cov > 0.5).astype(np.float64)
    c = 1.0
    if mk.sum() >= 1600:
        for _ in range(iters):
            c_new = H._gain_stft(x * mk, speech_fn(x - c * nh) * mk, nh * mk)
            done = abs(c_new - c) < 1e-4 * max(abs(c), 1e-6)
            c = c_new
            if done:
                break
    return x - c * nh, c


# ---------------------------------------------------------------- 성분 계산
def compute(xs, stages, gap, conf=None, mp=None, need=None, ens=None):
    """xs: 입력 배열 리스트, stages: cpu_stage 결과 리스트. need: 계산할 선택 성분 집합.
    need 항목: 'mp', 'mpd', 'gapgain', 'g_yg', 'self', 'self2', 'ens', 'post', 'e_yg', 'e_s'.
    ens: Ens 객체 (7차 앙상블 + 후처리망), 'ens'·'e_yg'·'e_s'·'post'에 필요."""
    need = set(need or [])
    from nr_ref.pipeline import enhance_signal
    C = []
    for x, (res, lags) in zip(xs, stages):
        x = np.asarray(x, np.float64)
        c = dict(x=x, res=res, lags=lags, route=route_of(res))
        C.append(c)
    # GAP(x)
    for c, g in zip(C, gap([c["x"] for c in C])):
        c["g0"] = g
    if "mp" in need and mp is not None:
        for c, m in zip(C, mp["B_shaped"]([c["x"] for c in C])):
            c["mp"] = m
    if "mpd" in need and mp is not None:
        for c, m in zip(C, mp["dns"]([c["x"] for c in C])):
            c["mpd"] = m
    # 템플릿 일치 파일: 이득 보정
    M = [c for c in C if c["res"] is not None]
    for c in M:
        y1, cov, depth, codes, base = c["res"]
        nh = c["x"] - y1
        c["cov"], c["base"], c["nh"] = cov, base, nh
        c["yg"], c["c_conf"] = refine_gain(c["x"], nh, cov, conf)
        if c["route"] == "nonspeech_approx":
            c["dsp_yg"] = enhance_signal(c["yg"])
        if "gapgain" in need:
            g1 = lambda z: gap([z], tta=dict(margin=0, shifts=[0], flip=False))[0]  # noqa: E731
            c["yg_gg"], c["c_gap"] = refine_gain(c["x"], nh, cov, g1, iters=8)
            if c["route"] == "nonspeech_approx":
                c["dsp_yg_gg"] = enhance_signal(c["yg_gg"])
    if "g_yg" in need and M:
        for c, g in zip(M, gap([c["yg"] for c in M])):
            c["g_yg"] = g
        if "gapgain" in need:
            for c, g in zip(M, gap([c["yg_gg"] for c in M])):
                c["g_yg_gg"] = g
    # 템플릿 없는 파일: 파일 안 반복 잡음 차감
    if "self" in need:
        from max.selftmpl import select_exact_lags, cancel_self
        R = []
        for c in C:
            if c["res"] is None and c["lags"]:
                L = select_exact_lags(c["x"], c["g0"], c["lags"])
                if L:
                    c["L"] = L + [0]
                    c["ys"], c["covs"] = cancel_self(c["x"], lambda z, s=c["g0"]: s, c["L"], iters=1, eps_rel=1e-3)
                    R.append(c)
        if R:
            for c, g in zip(R, gap([c["ys"] for c in R])):
                c["g_s"] = g
            if "self2" in need:
                for c in R:
                    c["ys2"], _ = cancel_self(c["x"], lambda z, s=c["g_s"]: s, c["L"], iters=1, eps_rel=1e-3)
                for c, g in zip(R, gap([c["ys2"] for c in R])):
                    c["g_s2"] = g
    # 7차: 여러 모델 앙상블(+ PESQ 후처리망)
    if ens is not None:
        def run(cs, src, dst, post_dst):
            if not cs:
                return
            es = ens([c[src] for c in cs])
            for c, e in zip(cs, es):
                c[dst] = e
            if "post" in need and ens.post is not None:
                for c, p in zip(cs, ens.post(es, [c[src] for c in cs])):
                    c[post_dst] = p
        if "ens" in need:
            run(C, "x", "e0", "p0")
        if "e_yg" in need:
            run(M, "yg", "e_yg", "p_yg")
        if "e_s" in need:
            run([c for c in C if "ys" in c], "ys", "e_s", "p_s")
    return C


class Ens:
    """앙상블: 구성원 출력(성형 공간) 가중 평균. post = 후처리망(없으면 None)."""

    def __init__(self, members, weights, P, post=None):
        self.members, self.weights, self.P, self.post = members, dict(weights), P, post

    def __call__(self, zs):
        from max.members import ensemble
        outs = {m: self.members.run(m, zs) for m, w in self.weights.items() if w > 0}
        return [ensemble({m: o[i] for m, o in outs.items()}, self.weights, self.P) for i in range(len(zs))]


def group_of(c):
    if c["route"] == "dl_only" and "ys" in c:
        return "dl_only_rep"
    return c["route"]


# ---------------------------------------------------------------- 후보 조합
def recipe5(route, yg, cov, base, dl, dsp_yg):
    """5차 inference_hybrid.py와 같은 경로별 처리 (yg와 dl만 바꿔 끼울 수 있게)."""
    if route == "noisex_approx":
        return dl
    if route == "nonspeech_approx":
        return dsp_yg
    if route == "noisex_partial":
        return shape_tmpl(cov * yg) + (1 - cov) * dl
    if route == "noisex_exact":
        return shape_tmpl(yg)
    if route == "nonspeech_partial":
        return cov * yg + (1 - cov) * base
    return yg


def recipes(c, P):
    """파일 하나의 후보 출력들 {이름: 파형}. P = 4차 성형 값."""
    sg = lambda y: shape_gap(y, P)  # noqa: E731
    R = {}
    dl = sg(c["g0"])
    R["dl"] = dl
    if "mp" in c:
        R["dl+mp"] = 0.5 * (dl + c["mp"])
        R["2dl+mp"] = (2 * dl + c["mp"]) / 3
    if "mpd" in c:
        R["dl+mpd"] = sg(0.5 * (c["g0"] + c["mpd"]))     # 성형 전 평균 후 성형 (MP-SENet DNS 원본 가중치)
        if "mp" in c:
            R["dl+mp+mpd"] = (dl + c["mp"] + sg(c["mpd"])) / 3
    if "e0" in c:
        R["ens"] = c["e0"]
        if "p0" in c:
            R["ens_post"] = c["p0"]
    g = group_of(c)
    if c["res"] is None:
        R["cur"] = dl
        if "e_s" in c:
            R["self_ens"] = c["e_s"]
            if "e0" in c:
                R["self_ens_avg"] = 0.5 * (c["e_s"] + c["e0"])
        if "ys" in c:
            gs = sg(c["g_s"]); cov = c["covs"]
            R["self"] = gs
            R["self_mix"] = cov * gs + (1 - cov) * dl
            R["self_avg"] = 0.5 * (gs + dl)
            if "g_s2" in c:
                R["self2"] = sg(c["g_s2"])
                R["self2_avg"] = 0.5 * (R["self2"] + dl)
        return R
    route, yg, cov, base = c["route"], c["yg"], c["cov"], c["base"]
    cur = recipe5(route, yg, cov, base, dl, c.get("dsp_yg"))
    R["cur"] = cur
    R["sg_yg"] = sg(yg)                      # 템플릿 차감 결과에 4차 성형
    if "g_yg" in c:
        gy = sg(c["g_yg"])
        R["gap_yg"] = gy                     # 템플릿 차감 후 GAP + 4차 성형
        R["avg_cur_gapyg"] = 0.5 * (cur + gy)
        if route in ("noisex_partial", "nonspeech_partial"):
            cov_part = shape_tmpl(cov * yg) if route == "noisex_partial" else cov * yg
            R["covfill_gapyg"] = cov_part + (1 - cov) * gy   # 덮인 구간 = 5차, 나머지 = GAP(yg)
    if "yg_gg" in c:
        R["cur_gapgain"] = recipe5(route, c["yg_gg"], cov, base, dl, c.get("dsp_yg_gg"))
        if "g_yg_gg" in c:
            R["gap_yg_gapgain"] = sg(c["g_yg_gg"])
    if "mp" in c and g != "nonspeech_exact":
        R["cur+mp"] = 0.5 * (cur + c["mp"])
    if "e_yg" in c:
        R["ens_yg"] = c["e_yg"]                       # 템플릿 뺀 신호에 앙상블
        R["avg_cur_ensyg"] = 0.5 * (cur + c["e_yg"])
        if "p_yg" in c:
            R["ens_yg_post"] = c["p_yg"]
    return R


def finalize(y, n):
    """5차와 같은 마무리: NaN 제거 -> 길이 맞춤 -> 클리핑 방지 (16-bit 저장은 호출하는 쪽)."""
    y = np.nan_to_num(np.asarray(y, np.float64))
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))


# ---------------------------------------------------------------- 설정 -> 필요한 성분
NEEDS = {"dl+mp": {"mp"}, "2dl+mp": {"mp"}, "cur+mp": {"mp"}, "dl+mpd": {"mpd"}, "dl+mp+mpd": {"mp", "mpd"},
         "gap_yg": {"g_yg"}, "avg_cur_gapyg": {"g_yg"}, "covfill_gapyg": {"g_yg"},
         "cur_gapgain": {"gapgain"}, "gap_yg_gapgain": {"gapgain", "g_yg"},
         "self": {"self"}, "self_mix": {"self"}, "self_avg": {"self"},
         "self2": {"self", "self2"}, "self2_avg": {"self", "self2"},
         "ens": {"ens"}, "ens_post": {"ens", "post"}, "ens_yg": {"e_yg"}, "avg_cur_ensyg": {"e_yg"},
         "ens_yg_post": {"e_yg", "post"}, "self_ens": {"self", "e_s"}, "self_ens_avg": {"self", "e_s", "ens"}}
ALL_NEEDS = {"mp", "mpd", "g_yg", "gapgain", "self", "self2"}
ENS_NEEDS = {"ens", "e_yg", "e_s", "post"}


def needs_for(cfg):
    s = set()
    for r in cfg["routes"].values():
        s |= NEEDS.get(r, set())
    return s


CONFIG_5TH = dict(
    note="5차 제출본과 같은 출력 (TTA 없음, 모든 그룹 'cur')",
    tta=dict(margin=0, shifts=[0], flip=False),
    routes={g: "cur" for g in GROUPS},
)
# 설정 파일이 없을 때 쓰는 값: 신호 처리(DSP) 출력을 쓰는 경로를 모두 GAP 기반으로 바꾼 안전판.
# Nonspeech 정확 일치(템플릿 차감 결과)만 5차 그대로 두고, 나머지 템플릿 경로는 템플릿을 뺀 신호에 GAP.
DEFAULT_CONFIG = dict(
    note="기본값(안전판): Nonspeech 정확 일치만 템플릿 출력, 나머지 템플릿 경로는 GAP(템플릿 뺀 신호), 템플릿 없음은 GAP",
    tta=dict(margin=0, shifts=[0], flip=False),
    routes=dict(dl_only="dl", dl_only_rep="dl", nonspeech_exact="cur", nonspeech_partial="gap_yg",
                nonspeech_approx="gap_yg", noisex_exact="gap_yg", noisex_partial="gap_yg", noisex_approx="gap_yg"),
)


def load_ens(cfg, gap, device, batch, need, P):
    """설정의 ensemble(구성원: 가중치)과 postnet(경로)으로 Ens를 만든다. 앙상블 설정이 없으면 None."""
    w = cfg.get("ensemble")
    if not w or not (need & ENS_NEEDS):
        return None
    from max.members import Members
    post = None
    pp = cfg.get("postnet")
    if pp and "post" in need:
        from max.postnet import Post
        post = Post(ROOT / pp, device)
    return Ens(Members(device, gap=gap, batch=batch), w, P, post)


def load_engine(device, batch, tta, need):
    import torch
    from max.engine import GAP, Conformer, MPSENet
    gap = GAP(ROOT / "weights" / "Predictor.pt", device, batch=batch, tta=tta)
    conf = Conformer(device)
    mp = {}
    if "mp" in need:
        mp["B_shaped"] = MPSENet(ROOT / "mpsenet" / "weights" / "B_shaped", device, ckpt="g_best")
    if "mpd" in need:
        mp["dns"] = MPSENet(ROOT / "mpsenet" / "weights" / "pretrained_dns", device, ckpt="g_best_dns")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return gap, conf, mp
