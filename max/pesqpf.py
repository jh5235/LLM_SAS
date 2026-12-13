"""PESQ 손실 후처리망 (최종 제출본).

딥러닝 갈래 출력 B(GAP Predictor + 4차 성형) 위에 시간·주파수 칸마다 이득을 곱합니다.
  Y = iSTFT( g · STFT(B) ),  g = 2·sigmoid(Net(log|B|, log|X|))  (0~2배, 학습 전에는 g = 1)
- Net: 선형층(257·2 -> 256) + LayerNorm + GELU -> 양방향 GRU 2층(은닉 256) -> 선형층(-> 257)
- 학습: torch-pesq 손실 + 0.3·mean|log|Y| - log|B||  (pesqpost/train_pf2.py, 과제 train + 다시 섞은 train + 공개 데이터 확장 혼합)
- 입력은 그 파일의 B와 Noisy X뿐이고, 파일마다 따로 처리합니다(배치는 계산만 묶음).
"""
import numpy as np
import torch
import torch.nn as nn

NFFT, HOP = 512, 128


class PF(nn.Module):
    def __init__(self, F=NFFT // 2 + 1, H=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(F * 2, H), nn.LayerNorm(H), nn.GELU())
        self.rnn = nn.GRU(H, H, num_layers=2, batch_first=True, bidirectional=True)
        self.out_g = nn.Linear(2 * H, F)
        self.register_buffer("win", torch.hann_window(NFFT))

    def forward(self, b, x):
        L = b.shape[-1]
        st = lambda w: torch.stft(w, NFFT, HOP, window=self.win, return_complex=True)
        Sb, Sx = st(b), st(x)
        h = torch.cat([torch.log1p(Sb.abs() * 10), torch.log1p(Sx.abs() * 10)], 1).transpose(1, 2)
        h, _ = self.rnn(self.inp(h))
        g = (2 * torch.sigmoid(self.out_g(h))).transpose(1, 2)
        return torch.istft(Sb * g, NFFT, HOP, window=self.win, length=L)


class PesqPostFilter:
    def __init__(self, path, device, batch=16):
        self.device, self.batch = device, batch
        self.net = PF().to(device).eval()
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(sd)

    @torch.no_grad()
    def __call__(self, ys, xs):
        """ys, xs: 같은 길이의 1차원 배열 목록 (파일마다 길이가 달라도 됨)."""
        out = []
        for y, x in zip(ys, xs):
            b = torch.from_numpy(np.asarray(y, np.float32))[None].to(self.device)
            xx = torch.from_numpy(np.asarray(x, np.float32))[None].to(self.device)
            out.append(self.net(b, xx)[0].double().cpu().numpy())
        return out
