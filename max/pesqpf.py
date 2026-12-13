"""PESQ 손실 후처리망 (7차: 4개 평균).

딥러닝 갈래 출력 B(GAP Predictor + 4차 성형) 위에 시간·주파수 칸마다 이득을 곱합니다.
  Y_k = iSTFT( g_k · STFT(B) ),  g_k = 2·sigmoid(Net_k(log|B|, log|X| [, DeWavLM(X)]))   (0~2배, 학습 전에는 g = 1)
  최종 Y = (Y_1 + ... + Y_K) / K
- Net: 선형층(257·2 -> H) + LayerNorm + GELU [+ DeWavLM 6개 층 가중합 -> H] -> 양방향 GRU 2층(은닉 H) -> 선형층(-> 257)
- 학습: torch-pesq 손실 + 0.3·mean|log|Y| - log|B||  (pesqpost/train_pf2.py)
- 입력은 그 파일의 B와 Noisy X뿐이고, 파일마다 따로 처리합니다.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

NFFT, HOP = 512, 128
SSL_DIMS = {2: (6, 1024)}   # 2 = GAP DeWavLM-Omni (층 4, 8, ..., 24)


class PF(nn.Module):
    def __init__(self, F=NFFT // 2 + 1, H=256, ssl=0):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(F * 2, H), nn.LayerNorm(H), nn.GELU())
        self.ssl = ssl
        if ssl:
            nl, D = SSL_DIMS[ssl]
            self.lw = nn.Parameter(torch.zeros(nl))
            self.sp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, H))
        self.rnn = nn.GRU(H, H, num_layers=2, batch_first=True, bidirectional=True)
        self.out_g = nn.Linear(2 * H, F)
        self.register_buffer("win", torch.hann_window(NFFT))

    def forward(self, b, x, sslf=None):
        L = b.shape[-1]
        st = lambda w: torch.stft(w, NFFT, HOP, window=self.win, return_complex=True)
        Sb, Sx = st(b), st(x)
        h = self.inp(torch.cat([torch.log1p(Sb.abs() * 10), torch.log1p(Sx.abs() * 10)], 1).transpose(1, 2))
        if self.ssl:
            e = (torch.softmax(self.lw, 0)[None, :, None, None] * sslf).sum(1)
            e = Fn.interpolate(self.sp(e).transpose(1, 2), size=h.shape[1], mode="linear", align_corners=False)
            h = h + e.transpose(1, 2)
        h, _ = self.rnn(h)
        g = (2 * torch.sigmoid(self.out_g(h))).transpose(1, 2)
        return torch.istft(Sb * g, NFFT, HOP, window=self.win, length=L)


class PesqPostFilter:
    """models: [{"path": ..., "hid": 256, "ssl": 0}, ...] (경로는 root 기준). 출력은 모델 평균."""

    def __init__(self, models, root, device, dewavlm=None):
        self.device = device
        self.nets, self.dew = [], None
        for m in models:
            net = PF(H=m.get("hid", 256), ssl=m.get("ssl", 0)).to(device).eval()
            sd = torch.load(Path(root) / m["path"], map_location="cpu", weights_only=True)
            sd = {k: v for k, v in sd.items() if not k.startswith("out_a")}
            net.load_state_dict(sd)
            self.nets.append(net)
        if any(n.ssl for n in self.nets):
            from max.dewavlm.extractor import DeWavLMFeat
            self.dew = DeWavLMFeat(Path(root) / dewavlm).to(device)
        self.ac = dict(device_type="cuda" if str(device).startswith("cuda") else "cpu", dtype=torch.bfloat16)

    @torch.no_grad()
    def __call__(self, ys, xs):
        """ys, xs: 같은 길이의 1차원 배열 목록 (파일마다 길이가 달라도 됨)."""
        out = []
        for y, x in zip(ys, xs):
            b = torch.from_numpy(np.asarray(y, np.float32))[None].to(self.device)
            xx = torch.from_numpy(np.asarray(x, np.float32))[None].to(self.device)
            f = None
            if self.dew is not None:
                with torch.autocast(**self.ac):
                    f = self.dew(xx)
                f = f.float()
            acc = sum(net(b, xx, f if net.ssl else None) for net in self.nets)
            out.append((acc / len(self.nets))[0].double().cpu().numpy())
        return out
