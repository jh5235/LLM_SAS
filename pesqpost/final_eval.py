"""6차 경로(템플릿 결합) + flip 출력에 PESQ 후처리망을 붙였을 때의 전체 점수.

  python final_eval.py --run runs/<이름> --data <세트 폴더> --base <inference_max 출력 폴더> --routes <routes.csv>

- 후처리망을 적용하는 레시피: dl(일치 없음), gap_yg(템플릿을 뺀 신호의 GAP + 성형). 템플릿 출력(cur)은 그대로.
- 후처리망 입력: 그 파일의 기존 출력 B와 noisy X (학습 때와 같은 형식).
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import score, paired
from train_pf2 import PF, SSL

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--data", required=True)
p.add_argument("--base", required=True)
p.add_argument("--routes", required=True)
p.add_argument("--apply", default="dl,gap_yg")
p.add_argument("--out", default=None)
a = p.parse_args()

dev = "cuda"
MODELS = []   # --run 에 쉼표로 여러 개를 주면 출력을 평균
for run in a.run.split(","):
    R = json.load(open(Path(run) / "result.json"))
    args = R["args"]
    assert len(R.get("keys", ["pred"])) == 1, "최종 경로에는 후보 1개(pred) 후처리망만 지원"
    args.setdefault("hid", 256); args.setdefault("ssl", 0)
    assert not args.get("gen"), "생성형 입력 후처리망은 지원하지 않음"
    model = PF(1, args["hid"], int(args["ssl"])).to(dev).eval()
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=dev))
    MODELS.append((model, SSL(int(args["ssl"])).to(dev) if args["ssl"] else None))
apply = set(a.apply.split(","))

rows = list(csv.DictReader(open(a.routes, encoding="utf-8")))
names = [r["file"] for r in rows]
d = Path(a.data)
X = np.stack([sf.read(d / "noisy" / n, dtype="float32")[0] for n in names])
C = []
for n in names:
    c, _ = sf.read(d / "clean" / n.replace("_noisy", ""), dtype="float32"); C.append(c[:X.shape[1]])
C = np.stack(C)
B = np.stack([sf.read(Path(a.base) / n, dtype="float32")[0] for n in names])
Y = B.copy()
idx = [i for i, r in enumerate(rows) if r["recipe"] in apply]
with torch.no_grad():
    for s in range(0, len(idx), 16):
        ii = idx[s:s + 16]
        b = torch.from_numpy(B[ii]).to(dev)[:, None]
        x = torch.from_numpy(X[ii]).to(dev)
        acc = 0
        for model, ssl in MODELS:
            sf_ = None if ssl is None else ssl(b[:, 0] if ssl.kind == 1 else x)
            acc = acc + model(b, x, sf_)[0]
        Y[ii] = (acc / len(MODELS)).cpu().numpy()
pb, sb = score(C, B); py, sy = score(C, Y)
groups = sorted(set(r["group"] for r in rows))
print(f"후처리망 적용 {len(idx)}/{len(rows)}개 (레시피 {sorted(apply)})")
for g in groups + ["ALL"]:
    ii = np.array([i for i, r in enumerate(rows) if g == "ALL" or r["group"] == g])
    m, ci, b_, w_ = paired(py[ii], pb[ii])
    print(f"  {g:18s} n={len(ii):4d}  6차+flip {pb[ii].mean():.4f} (SNR {sb[ii].mean():6.2f}) -> +후처리망 {py[ii].mean():.4f} "
          f"(SNR {sy[ii].mean():6.2f})  {m:+.4f}±{ci:.4f}  좋아짐 {b_} / 나빠짐 {w_}")
if a.out:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for n, y in zip(names, Y):
        y = y * min(1.0, 0.99 / (np.abs(y).max() + 1e-8))
        sf.write(Path(a.out) / n, y, 16000, subtype="PCM_16")
    with open(Path(a.out).parent / (Path(a.out).name + "_per_file.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["file", "group", "recipe", "pesq_base", "pesq_pf", "snr_base", "snr_pf"])
        for i, r in enumerate(rows):
            w.writerow([r["file"], r["group"], r["recipe"], f"{pb[i]:.4f}", f"{py[i]:.4f}", f"{sb[i]:.3f}", f"{sy[i]:.3f}"])
