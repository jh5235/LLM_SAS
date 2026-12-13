"""후처리망 후보(단일·평균)를 고르기 세트로 고르고, unseen·unknown으로 확인, fresh1은 고른 것과 기준만 한 번 잼.

  python sel_eval.py --runs e_lam0.3,e_s1,e_h512,e_dew
후보: 각 단일, 확장 데이터 3개 평균(e_lam0.3,e_s1,e_h512), 전체 평균. 기준 = e_lam0.3 (6차 제출본).
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from common import load, score, paired
from train_pf2 import PF, SSL, cand

p = argparse.ArgumentParser(); p.add_argument("--runs", required=True); p.add_argument("--train_sets", default="train,remix1,ext1"); p.add_argument("--groups", default="")
a = p.parse_args()
runs = a.runs.split(","); dev = "cuda"; HERE = Path(__file__).resolve().parent

def prep(split):
    d = load(split); d["K"] = cand(split, "pred")[:, None]; return d
tr = [prep(s) for s in a.train_sets.split(",")]
codes = np.unique(np.concatenate([d["noise"] for d in tr]))
hold = set(np.random.default_rng(123).choice(codes, max(1, len(codes) // 5), replace=False))
S = {k: np.concatenate([d[k][np.array([n in hold for n in d["noise"]])] for d in tr]) for k in ("K", "X", "C")}
del tr
sets = {"sel": S, "unseen": prep("unseen"), "unknown": prep("unknown"), "fresh1": prep("fresh1")}
print("고르기", len(S["K"]), {k: len(v["K"]) for k, v in sets.items()}, flush=True)

out = {}
for r in runs:
    A = json.load(open(HERE / "runs" / r / "result.json"))["args"]
    k = int(A.get("ssl", 0)); m = PF(1, A.get("hid", 256), k).to(dev).eval()
    m.load_state_dict(torch.load(HERE / "runs" / r / "best.pt", map_location=dev))
    ssl = SSL(k).to(dev) if k else None
    for sn, D in sets.items():
        Y = []
        with torch.no_grad():
            for i in range(0, len(D["K"]), 16):
                b = torch.from_numpy(D["K"][i:i + 16]).to(dev); x = torch.from_numpy(D["X"][i:i + 16]).to(dev)
                f = None if ssl is None else ssl(b[:, 0] if k == 1 else x)
                Y.append(m(b, x, f)[0].cpu().numpy())
        out[(r, sn)] = np.concatenate(Y)
    del m, ssl; torch.cuda.empty_cache(); print("done", r, flush=True)

C = {r: [r] for r in runs}
if a.groups:   # 이름=run1+run2;이름2=...
    for g in a.groups.split(";"):
        k, v = g.split("="); C[k] = v.split("+")
else:
    ext3 = [r for r in ["e_lam0.3", "e_s1", "e_h512"] if r in runs]
    C["avg(" + "+".join(ext3) + ")"] = ext3
    C["avg(all)"] = runs
def Y(c, sn): return sum(out[(r, sn)] for r in C[c]) / len(C[c])
P = {}
for sn in ["sel", "unseen", "unknown"]:
    for c in C:
        P[(c, sn)] = score(sets[sn]["C"], Y(c, sn))
base = "e_lam0.3"
print("\n후보            고르기(Δ vs 6차)            unseen                     unknown")
for c in C:
    s = []
    for sn in ["sel", "unseen", "unknown"]:
        m_, ci, b_, w_ = paired(P[(c, sn)][0], P[(base, sn)][0])
        s.append(f"{P[(c, sn)][0].mean():.4f} ({m_:+.4f}±{ci:.4f})")
    print(f"{c:30s} " + "  ".join(s))
_bab = np.array([str(n) == "babble" for n in sets["unseen"]["noise"]])
print(f"\nunseen babble {int(_bab.sum())}개:")
for c in C:
    m_, ci, b_, w_ = paired(P[(c, "unseen")][0][_bab], P[(base, "unseen")][0][_bab])
    print(f"  {c:30s} {P[(c, 'unseen')][0][_bab].mean():.4f} ({m_:+.4f}±{ci:.4f})")
best = max(C, key=lambda c: P[(c, "sel")][0].mean())
print(f"\n고르기 세트로 고른 후보: {best}")
ok = all(paired(P[(best, sn)][0], P[(base, sn)][0])[0] > 0 for sn in ["unseen", "unknown"])
print("unseen·unknown 모두 향상:", ok)
pb, sb = score(sets["fresh1"]["C"], Y(base, "fresh1")); pc, sc = score(sets["fresh1"]["C"], Y(best, "fresh1"))
p0, s0 = score(sets["fresh1"]["C"], sets["fresh1"]["K"][:, 0])
m_, ci, b_, w_ = paired(pc, pb)
print(f"[fresh1 한 번] 4차 {p0.mean():.4f} | 6차 후처리망 {pb.mean():.4f} (SNR {sb.mean():.2f}) | {best} {pc.mean():.4f} (SNR {sc.mean():.2f})  {m_:+.4f}±{ci:.4f} {b_}/{w_}")
json.dump({"best": best, "members": C[best], "ok": ok}, open(HERE / "sel_choice.json", "w"))
