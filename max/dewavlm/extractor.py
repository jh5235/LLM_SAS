# 원본: GAP-URGENet models/wavlm/feature_extractor_plc.py (Copyright 2025 Cisco Systems, Apache-2.0, LICENSE_pase)
# 바꾼 점 (7차 제출용):
#   - 가중치를 fp16으로 줄여 100 MB 미만 조각(weights/dewavlm/*.part*)으로 나눠 저장했으므로, 조각을 이어 붙여 읽음
#   - 패킷 손실 마스크(PLC)는 쓰지 않음 (mask=False 경로만)
#   - torchaudio 의존을 없앰 (입력은 항상 16 kHz)
"""GAP-URGENet의 DeWavLM-Omni(잡음에 강하게 다시 학습한 WavLM-Large) 중간층 특징."""
import io
from pathlib import Path

import torch
import torch.nn as nn

from .WavLM import WavLM, WavLMConfig


def load_parts(prefix):
    """prefix.part00, part01, ... 을 이어 붙여 torch.load."""
    parts = sorted(Path(prefix).parent.glob(Path(prefix).name + ".part*"))
    if not parts:
        raise FileNotFoundError(f"{prefix}.part* 가 없습니다")
    buf = io.BytesIO(b"".join(p.read_bytes() for p in parts))
    return torch.load(buf, map_location="cpu", weights_only=False)


class DeWavLMFeat(nn.Module):
    def __init__(self, prefix, layers=(4, 8, 12, 16, 20, 24)):
        super().__init__()
        ck = load_parts(prefix)
        self.wavlm = WavLM(WavLMConfig(ck["cfg"]))
        self.wavlm.load_state_dict({k: v.float() for k, v in ck["model"].items()})
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False
        self.layers = list(layers)

    @staticmethod
    def pad(x):
        if x.shape[1] % 320 != 80:
            x = nn.functional.pad(x, [0, x.shape[1] // 320 * 320 + 80 - x.shape[1]])
        return x

    @torch.no_grad()
    def forward(self, wav):
        """wav: (B, L) 16 kHz -> (B, len(layers), T', 1024), 층마다 layer_norm."""
        res = self.wavlm.extract_features(self.pad(wav), output_layer=max(self.layers), mask=False)[0]
        reps = res["layer_reps"]
        return torch.stack([nn.functional.layer_norm(reps[i], reps[i].shape[1:], eps=1e-6) for i in self.layers], 1)
