"""딥러닝 모델 실행부: GAP Predictor(TTA), MP-SENet B_shaped(선택), 이득 보정용 Conformer.

모든 모델은 파일 하나를 따로 처리합니다. 여러 파일을 한 배치로 묶는 것은 계산만 묶는 것이고,
GAP·MP-SENet은 배치의 각 행을 따로 정규화하므로 다른 파일의 정보가 섞이지 않습니다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FS = 16000


def _np(t):
    return t.detach().float().cpu().numpy().astype(np.float64)


class GAP:
    """GAP-URGENet Predictor + TTA.

    tta = dict(margin=M, shifts=[s1, s2, ...], flip=bool)
      - 각 구성원: 앞에 (M + s), 뒤에 (M + S - s) 만큼 0을 붙여 모두 같은 길이로 만든 뒤 추론하고 원래 구간만 잘라냄.
        S = max(shifts). 원래 신호의 끝이 입력 끝에 오지 않으므로 4차 TTA의 끝부분 튐이 생기지 않습니다.
      - flip=True면 각 구성원을 부호를 뒤집어 한 번 더 추론(-f(-x)).
      - 기본값(margin 0, shifts [0], flip False)은 4차 inference.py와 똑같은 출력입니다.
    """

    def __init__(self, ckpt, device, batch=8, tta=None):
        sys.path.insert(0, str(ROOT))
        from model.tfgridnet import TFGridNet
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.m = TFGridNet(**ck["cfg"]); self.m.load_state_dict(ck["model"])
        self.m = self.m.to(device).eval()
        self.device, self.batch = device, batch
        self.set_tta(tta)

    def set_tta(self, tta):
        t = dict(margin=0, shifts=[0], flip=False)
        t.update(tta or {})
        self.tta = t

    @torch.no_grad()
    def _raw(self, X):  # X: (B, T) tensor on device
        return self.m(X, sr=FS).float()

    @torch.no_grad()
    def __call__(self, xs, tta=None):
        """xs: 같은 길이 1차원 배열들의 리스트 -> 같은 길이 출력 리스트(성형 전)."""
        t = dict(self.tta); t.update(tta or {})
        if not xs:
            return []
        out = []
        for i in range(0, len(xs), self.batch):
            chunk = xs[i:i + self.batch]
            lens = {len(x) for x in chunk}
            groups = [chunk] if len(lens) == 1 else [[x] for x in chunk]
            for g in groups:
                n = len(g[0])
                X = torch.from_numpy(np.stack(g).astype(np.float32)).to(self.device)
                M, S = int(t["margin"]), max(int(s) for s in t["shifts"])
                acc = torch.zeros(len(g), n, device=self.device); k = 0
                for s in t["shifts"]:
                    for sign in ([1, -1] if t["flip"] else [1]):
                        Xp = torch.nn.functional.pad(X * sign, (M + s, M + S - s)) if (M or S) else X * sign
                        y = self._raw(Xp) * sign
                        acc += y[:, M + s:M + s + n]; k += 1
                out.extend(_np(acc / k))
        return out


class MPSENet:
    """MP-SENet. B_shaped(2차 제출본, 성형한 clean이 목표라 출력이 이미 성형됨) 또는 pretrained_dns(공식 DNS 가중치, 성형 안 됨)."""

    def __init__(self, wdir, device, ckpt="g_best"):
        sys.path.insert(0, str(ROOT / "mpsenet"))
        from mpsenet_env import AttrDict
        from mpsenet_models.model import MPNet
        h = AttrDict(json.loads((Path(wdir) / "config.json").read_text()))
        self.h = h
        self.m = MPNet(h).to(device)
        sd = torch.load(Path(wdir) / ckpt, map_location=device, weights_only=False)
        self.m.load_state_dict(sd["generator"]); self.m.eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, xs):
        from mpsenet_dataset import mag_pha_stft, mag_pha_istft
        h, out = self.h, []
        for x in xs:  # MP-SENet 원래 추론과 같게 파일마다 RMS 정규화
            w = torch.from_numpy(np.asarray(x, np.float32)).to(self.device)
            nf = torch.sqrt(len(w) / (torch.sum(w ** 2) + 1e-12))
            amp, pha, _ = mag_pha_stft((w * nf)[None], h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            a, p, _ = self.m(amp, pha)
            y = mag_pha_istft(a, p, h.n_fft, h.hop_size, h.win_size, h.compress_factor)[0] / nf
            y = _np(y)
            out.append(y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y))))
        return out


class Conformer:
    """5차 템플릿 이득 보정에 쓰는 작은 Conformer (hybrid/weights)."""

    def __init__(self, device):
        sys.path.insert(0, str(ROOT / "hybrid"))
        from models import build
        wd = ROOT / "hybrid" / "weights"
        cfg = json.loads((wd / "config.json").read_text())
        net = build(cfg["model"], **json.loads(cfg["kw"]))
        sd = torch.load(wd / "weights.pt", map_location="cpu")
        net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        self.m = net.to(device).eval(); self.device = device

    @torch.no_grad()
    def __call__(self, z):
        return _np(self.m(torch.from_numpy(np.asarray(z, np.float32))[None].to(self.device))["wave"][0])
