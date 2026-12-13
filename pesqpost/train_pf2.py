"""PESQ 손실 후처리망 확장판: 여러 후보 출력의 칸별 융합 + (선택) WavLM-Base+ 특징.

  python train_pf2.py --name fuse3 --extra tflo_dns,cv_mfgan16k,mp_dns
  python train_pf2.py --name fuse3_gen_ssl --extra tflo_dns,cv_mfgan16k,mp_dns,gen --ssl 1

- 후보: B = shape(GAP 예측) (4차) + --extra 의 각 모델 출력(성형 후).
  extra 이름: 08_ens 캐시 구성원(tflo_dns, cv_mfgan16k, mp_dns, ...) 또는 gen / fuse (09 캐시, GAP 생성형 가지 / PostNet).
- 출력: Y = iSTFT( g * sum_k a_k S_k ),  a = softmax(칸별 로짓; 처음엔 B에 거의 1), g = 2*sigmoid (처음 1)
- 특징: 후보와 noisy의 log 크기 (+ WavLM-Base+ 12층 가중합, 고정 가중치)
- 손실: torch-pesq + lam * |log|Y| - log|B||
- 고르기/확인: train_pf.py와 같음 (train 잡음 코드 20% 통째 제외 세트, 확인 = val/unseen/unknown)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
from torch_pesq import PesqLoss
from common import ENS, load, shape_all, score, paired

HERE = Path(__file__).resolve().parent
NFFT, HOP = 512, 128
ENS_DIR = {"remix1": "remix1b"}  # remix1 의 공개 모델 출력은 remix1b 에 (같은 seed 로 다시 만든 세트)


def cand(split, key):
    """성형한 후보 출력 (캐시)."""
    f = HERE / "cache" / split / f"{key}_shaped.npy"
    if f.exists():
        return np.load(f).astype(np.float32)
    if key in ("pred",):
        src = ENS / "cache" / split / "gap.npy"
    elif key in ("gen", "fuse"):
        src = HERE / "cache" / split / f"{key}.npy"
    else:
        src = ENS / "cache" / ENS_DIR.get(split, split) / f"{key}.npy"
    A = np.load(src).astype(np.float32)
    if key != "mp_shaped":
        A = shape_all(A)
    f.parent.mkdir(parents=True, exist_ok=True); np.save(f, A.astype(np.float16))
    return A.astype(np.float32)


SSL_DIMS = {1: (12, 768), 2: (6, 1024)}   # 1 = WavLM-Base+ (4차 출력 입력), 2 = GAP DeWavLM-Omni (Noisy 입력)
DEW_LAYERS = [4, 8, 12, 16, 20, 24]


class SSL(nn.Module):
    def __init__(self, kind=1):
        super().__init__()
        self.kind = kind
        if kind == 1:
            import torchaudio
            self.m = torchaudio.pipelines.WAVLM_BASE_PLUS.get_model().eval()
        else:
            import sys as _s
            _s.path.insert(0, str(HERE.parent / "06_predictor_finetune/architectures/gap_urgenet"))
            from models.wavlm.feature_extractor_plc import WavLM_feat
            self.m = WavLM_feat(str(HERE.parent / "06_predictor_finetune/ckpt/gap/DeWavLM-Omni.pt"),
                                output_layer=DEW_LAYERS).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        if self.kind == 1:
            fs, _ = self.m.extract_features(x)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fs = self.m(x, sr=16000, mask=False)
            fs = [f.float() for f in fs]
        return torch.stack(fs, 1)  # (B,nl,T',D)


class PF(nn.Module):
    def __init__(self, K, H=256, ssl=False, F=NFFT // 2 + 1):
        super().__init__()
        self.K = K
        self.inp = nn.Sequential(nn.Linear(F * (K + 1), H), nn.LayerNorm(H), nn.GELU())
        self.ssl = ssl
        if ssl:
            nl, D = SSL_DIMS[int(ssl)]
            self.lw = nn.Parameter(torch.zeros(nl))
            self.sp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, H))
        self.rnn = nn.GRU(H, H, num_layers=2, batch_first=True, bidirectional=True)
        self.out_g = nn.Linear(2 * H, F)
        nn.init.zeros_(self.out_g.weight); nn.init.zeros_(self.out_g.bias)
        if K > 1:
            self.out_a = nn.Linear(2 * H, F * K)
            nn.init.zeros_(self.out_a.weight)
            b = torch.zeros(K, F); b[0] = 6.0
            with torch.no_grad(): self.out_a.bias.copy_(b.flatten())
        self.register_buffer("win", torch.hann_window(NFFT))

    def stft(self, x):
        return torch.stft(x, NFFT, HOP, window=self.win, return_complex=True)

    def forward(self, cands, x, sslf=None):
        """cands: (B,K,L) 첫 번째 = 4차 출력. sslf: (B,12,T',768) 또는 None."""
        Bn, K, L = cands.shape
        S = self.stft(cands.reshape(Bn * K, L)).reshape(Bn, K, -1, cands.shape[-1] // HOP + 1)  # (B,K,F,T)
        Sx = self.stft(x)
        feats = torch.cat([torch.log1p(S.abs() * 10).flatten(1, 2), torch.log1p(Sx.abs() * 10)], 1)  # (B,(K+1)F,T)
        T = feats.shape[-1]
        h = self.inp(feats.transpose(1, 2))
        if self.ssl:
            e = (torch.softmax(self.lw, 0)[None, :, None, None] * sslf).sum(1)  # (B,T',768)
            e = Fn.interpolate(self.sp(e).transpose(1, 2), size=T, mode="linear", align_corners=False)
            h = h + e.transpose(1, 2)
        h, _ = self.rnn(h)
        g = (2 * torch.sigmoid(self.out_g(h))).transpose(1, 2)  # (B,F,T)
        if K > 1:
            a = torch.softmax(self.out_a(h).reshape(Bn, T, K, -1), 2).permute(0, 2, 3, 1)  # (B,K,F,T)
            M = (a * S).sum(1)
        else:
            M = S[:, 0]
        y = torch.istft(M * g, NFFT, HOP, window=self.win, length=L)
        return y, S[:, 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--extra", default="")
    p.add_argument("--ssl", type=int, default=0)
    p.add_argument("--hid", type=int, default=256)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_sets", default="train,remix1")
    p.add_argument("--init", default="", help="이어서 학습할 runs/<이름> (같은 구조)")
    p.add_argument("--hold_sets", default="", help="고르기 분할을 정할 세트 (기본: train_sets 전체)")
    a = p.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "cuda"
    keys = ["pred"] + [k for k in a.extra.split(",") if k]
    out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    print(f"후보 {keys}, ssl {a.ssl}, hid {a.hid}, lam {a.lam}", flush=True)

    def prep(split):
        d = load(split)
        d["K"] = np.stack([cand(split, k) for k in keys], 1)  # (N,K,L)
        return d

    names_tr = a.train_sets.split(",")
    tr = [prep(s_) for s_ in names_tr]
    hs = [n for n in (a.hold_sets or a.train_sets).split(",") if n in names_tr]
    codes = np.unique(np.concatenate([d["noise"] for d, n in zip(tr, names_tr) if n in hs]))
    hold = set(np.random.default_rng(123).choice(codes, max(1, len(codes) // 5), replace=False))
    for d, n in zip(tr, names_tr):   # hold_sets 밖의 세트: 같은 고르기 분할을 유지하려고 따로 20%를 뺌
        if n not in hs:
            c2 = np.unique(d["noise"]); hold |= set(np.random.default_rng(124).choice(c2, max(1, len(c2) // 5), replace=False))
    def part(sel):
        return {k: np.concatenate([d[k][np.array([(n in hold) == sel for n in d["noise"]])] for d in tr])
                for k in ("K", "X", "C")}
    T, S = part(False), part(True)
    print(f"학습 {len(T['K'])}개 / 고르기 {len(S['K'])}개", flush=True)
    s_base, _ = score(S["C"], S["K"][:, 0])
    print(f"고르기 세트 4차 기준 {s_base.mean():.4f}", flush=True)

    ssl = SSL(a.ssl).to(dev) if a.ssl else None
    model = PF(len(keys), a.hid, a.ssl).to(dev)
    print(f"학습 파라미터 {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M", flush=True)
    lossf = PesqLoss(1.0, sample_rate=16000).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    def fwd(Kc, X):
        sf = None if ssl is None else ssl(Kc[:, 0] if ssl.kind == 1 else X)
        return model(Kc, X, sf)

    def run(D, bs=16):
        out_ = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(D["K"]), bs):
                out_.append(fwd(torch.from_numpy(D["K"][i:i + bs]).to(dev),
                                torch.from_numpy(D["X"][i:i + bs]).to(dev))[0].cpu().numpy())
        model.train()
        return np.concatenate(out_)

    best, best_ep, bad, log = s_base.mean(), 0, 0, []
    if a.init:   # 이미 학습한 모델에서 이어서 학습 (재활용). 시작점 점수를 기준으로 삼아, 나빠지면 시작점이 남음
        model.load_state_dict(torch.load(HERE / "runs" / a.init / "best.pt", map_location=dev))
        p0, _ = score(S["C"], run(S)); best = p0.mean()
        print(f"시작점 {a.init}: 고르기 PESQ {best:.4f}", flush=True)
    torch.save(model.state_dict(), out / "best.pt")
    n = len(T["K"])
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); perm = rng.permutation(n); tl = []
        for i in range(0, n - a.bs + 1, a.bs):
            idx = np.sort(perm[i:i + a.bs])
            Kc = torch.from_numpy(T["K"][idx]).to(dev)
            y, Sb = fwd(Kc, torch.from_numpy(T["X"][idx]).to(dev))
            lp = lossf(torch.from_numpy(T["C"][idx]).to(dev), y).mean()
            Sy = torch.stft(y, NFFT, HOP, window=model.win, return_complex=True)
            reg = (torch.log(Sy.abs() + 1e-5) - torch.log(Sb.abs() + 1e-5)).abs().mean()
            loss = lp + a.lam * reg
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl.append([lp.item(), reg.item()])
        ps, ss = score(S["C"], run(S))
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
        Y = run(d)
        np.save(out / f"out_{sp}.npy", Y.astype(np.float16))
        p1, s1 = score(d["C"], Y); p0, s0 = score(d["C"], d["K"][:, 0])
        m, ci, b, w = paired(p1, p0)
        res[sp] = dict(base=float(p0.mean()), pf=float(p1.mean()), snr_base=float(s0.mean()), snr_pf=float(s1.mean()),
                       diff=float(m), ci=float(ci), better=b, worse=w)
        print(f"[{sp}] 4차 {p0.mean():.4f} (SNR {s0.mean():.2f}) -> 후처리망 {p1.mean():.4f} (SNR {s1.mean():.2f})  "
              f"{m:+.4f}±{ci:.4f}  좋아짐 {b} / 나빠짐 {w}", flush=True)
    json.dump(dict(args=vars(a), keys=keys, best_ep=best_ep, log=log, check=res), open(out / "result.json", "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
