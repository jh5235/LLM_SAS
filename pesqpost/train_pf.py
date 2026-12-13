"""PESQ 손실 후처리망: 4차 출력(GAP 예측 + 성형) 위에 시간·주파수별 이득을 학습합니다.

  python train_pf.py --name nogen --gen 0
  python train_pf.py --name gen   --gen 1      # 생성형 가지(LM 경로) 출력을 섞을 수 있게 함

- 입력: B = shape(pred), X = noisy, (G = shape(gen)). STFT 512/128.
- 출력: Y = istft( g * ((1-w) * B + w * G) ),  g = 2*sigmoid(.) (처음 1), w = sigmoid(.) (처음 ~0)
  -> 처음에는 Y = B (4차와 같음)에서 시작합니다.
- 손실: torch-pesq(clean, Y) + lam * |log|Y| - log|B||  (4차에서 너무 멀어지지 않게)
- 고르기: train 잡음 코드 20%를 통째로 학습에서 뺀 '처음 보는 잡음' 세트의 공식 PESQ-WB (원본+remix1).
- 확인: val / unseen / unknown (학습·고르기에 쓰지 않음), 4차(B)와 짝지어 비교.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch_pesq import PesqLoss
from common import load, shape_all, score, paired

HERE = Path(__file__).resolve().parent
NFFT, HOP = 512, 128


def shaped(split, d, key):
    f = HERE / "cache" / split / f"{key}_shaped.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    A = shape_all(d[key]); f.parent.mkdir(parents=True, exist_ok=True); np.save(f, A.astype(np.float16))
    return A


class PF(nn.Module):
    def __init__(self, gen, F=NFFT // 2 + 1, H=256):
        super().__init__()
        self.gen = gen
        cin = 3 if gen else 2
        self.inp = nn.Sequential(nn.Linear(F * cin, H), nn.LayerNorm(H), nn.GELU())
        self.rnn = nn.GRU(H, H, num_layers=2, batch_first=True, bidirectional=True)
        self.out_g = nn.Linear(2 * H, F)
        nn.init.zeros_(self.out_g.weight); nn.init.zeros_(self.out_g.bias)
        if gen:
            self.out_w = nn.Linear(2 * H, F)
            nn.init.zeros_(self.out_w.weight); nn.init.constant_(self.out_w.bias, -6.0)
        self.register_buffer("win", torch.hann_window(NFFT))

    def stft(self, x):
        return torch.stft(x, NFFT, HOP, window=self.win, return_complex=True)  # (B,F,T)

    def forward(self, b, x, g=None):
        L = b.shape[-1]
        Sb, Sx = self.stft(b), self.stft(x)
        feats = [torch.log1p(Sb.abs() * 10), torch.log1p(Sx.abs() * 10)]
        if self.gen:
            Sg = self.stft(g); feats.append(torch.log1p(Sg.abs() * 10))
        h = torch.cat(feats, 1).transpose(1, 2)  # (B,T,F*c)
        h, _ = self.rnn(self.inp(h))
        gain = (2 * torch.sigmoid(self.out_g(h))).transpose(1, 2)
        S = Sb
        if self.gen:
            w = torch.sigmoid(self.out_w(h)).transpose(1, 2)
            S = (1 - w) * Sb + w * Sg
        y = torch.istft(S * gain, NFFT, HOP, window=self.win, length=L)
        return y, Sb


def run(model, B, X, G, dev, bs=32):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(B), bs):
            t = lambda A: torch.from_numpy(A[i:i + bs]).to(dev) if A is not None else None
            out.append(model(t(B), t(X), t(G))[0].cpu().numpy())
    model.train()
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--gen", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda"
    out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)

    def prep(split):
        d = load(split)
        d["B"] = shaped(split, d, "pred")
        d["G"] = shaped(split, d, "gen") if a.gen else None
        return d

    tr = [prep("train"), prep("remix1")]
    codes = np.unique(tr[0]["noise"])
    hold = set(np.random.default_rng(123).choice(codes, max(1, len(codes) // 5), replace=False))
    def part(sel):
        keys = ["B", "X", "C"] + (["G"] if a.gen else [])
        r = {k: np.concatenate([d[k][np.array([(n in hold) == sel for n in d["noise"]])] for d in tr]) for k in keys}
        r.setdefault("G", None); return r
    T, S = part(False), part(True)
    print(f"학습 {len(T['B'])}개 / 고르기(처음 보는 잡음 {len(hold)}종) {len(S['B'])}개", flush=True)
    s_base, _ = score(S["C"], S["B"])
    print(f"고르기 세트 4차 기준 {s_base.mean():.4f}", flush=True)

    model = PF(a.gen).to(dev)
    lossf = PesqLoss(1.0, sample_rate=16000).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    best, best_ep, bad, log = s_base.mean(), 0, 0, []
    torch.save(model.state_dict(), out / "best.pt")
    n = len(T["B"])
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); perm = rng.permutation(n); tl = []
        for i in range(0, n - a.bs + 1, a.bs):
            idx = np.sort(perm[i:i + a.bs])
            t = lambda k: torch.from_numpy(T[k][idx]).to(dev) if T[k] is not None else None
            c = t("C")
            y, Sb = model(t("B"), t("X"), t("G"))
            lp = lossf(c, y).mean()
            Sy = torch.stft(y, NFFT, HOP, window=model.win, return_complex=True)
            reg = (torch.log(Sy.abs() + 1e-5) - torch.log(Sb.abs() + 1e-5)).abs().mean()
            loss = lp + a.lam * reg
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl.append([lp.item(), reg.item()])
        Ys = run(model, S["B"], S["X"], S["G"], dev)
        ps, ss = score(S["C"], Ys)
        m, ci, b, w = paired(ps, s_base)
        tl = np.mean(tl, 0)
        rec = dict(ep=ep, loss_pesq=float(tl[0]), reg=float(tl[1]), sel=float(ps.mean()), snr=float(ss.mean()),
                   diff=float(m), sec=time.time() - t0)
        log.append(rec)
        print(f"ep{ep:02d} 손실 {tl[0]:.4f} reg {tl[1]:.3f} | 고르기 PESQ {ps.mean():.4f} SNR {ss.mean():.2f} "
              f"vs 4차 {m:+.4f}±{ci:.4f} ({b}/{w})  {rec['sec']:.0f}s", flush=True)
        if ps.mean() > best:
            best, best_ep, bad = ps.mean(), ep, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    print(f"가장 좋은 시점: ep{best_ep} ({best:.4f}, 4차 {s_base.mean():.4f})", flush=True)

    model.load_state_dict(torch.load(out / "best.pt")); res = {}
    for sp in ["val", "unseen", "unknown"]:
        d = prep(sp)
        Y = run(model, d["B"], d["X"], d["G"], dev)
        p1, s1 = score(d["C"], Y); p0, s0 = score(d["C"], d["B"])
        m, ci, b, w = paired(p1, p0)
        res[sp] = dict(base=float(p0.mean()), pf=float(p1.mean()), snr_base=float(s0.mean()), snr_pf=float(s1.mean()),
                       diff=float(m), ci=float(ci), better=b, worse=w)
        print(f"[{sp}] 4차 {p0.mean():.4f} (SNR {s0.mean():.2f}) -> 후처리망 {p1.mean():.4f} (SNR {s1.mean():.2f})  "
              f"{m:+.4f}±{ci:.4f}  좋아짐 {b} / 나빠짐 {w}", flush=True)
    json.dump(dict(args=vars(a), best_ep=best_ep, log=log, check=res), open(out / "result.json", "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
