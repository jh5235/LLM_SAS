"""Candidate speech-enhancement models (all take a waveform batch [B, L] and return a waveform batch).

Every model exposes:
    forward(noisy_wave) -> dict(wave=..., mag=..., com=...)   (com = compressed complex spectrum [B, F, T, 2])
    stft settings: n_fft, hop, compress
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- STFT helpers
class STFTMixin:
    def setup_stft(self, n_fft, hop, compress):
        self.n_fft, self.hop, self.compress = n_fft, hop, compress
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def stft(self, x):
        return torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)

    def istft(self, X, length):
        return torch.istft(X, self.n_fft, self.hop, window=self.window, length=length)

    def compress_spec(self, X):
        mag = X.abs().clamp_min(1e-8)
        cmag = mag ** self.compress
        return cmag, torch.angle(X)

    def decompress(self, cmag, pha):
        mag = cmag.clamp_min(0) ** (1.0 / self.compress)
        return torch.polar(mag, pha)


# ----------------------------------------------------------------------------- 1. TA baseline
class MaskCNN(nn.Module, STFTMixin):
    def __init__(self, n_fft=512, hop=128, ch=(64, 64), ks=(5, 3, 1)):
        super().__init__()
        self.setup_stft(n_fft, hop, 0.3)
        b = n_fft // 2 + 1
        self.net = nn.Sequential(
            nn.Conv1d(b, ch[0], ks[0], padding=ks[0] // 2), nn.ReLU(),
            nn.Conv1d(ch[0], ch[1], ks[1], padding=ks[1] // 2), nn.ReLU(),
            nn.Conv1d(ch[1], b, ks[2], padding=ks[2] // 2), nn.Sigmoid())

    def forward(self, wave):
        X = self.stft(wave)
        mask = self.net(torch.log1p(X.abs()))
        Y = mask * X
        cm, ph = self.compress_spec(Y)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm, pha=ph, spec=Y)


# ----------------------------------------------------------------------------- 2. MetricGAN+-style BLSTM
class LearnableSigmoid(nn.Module):
    def __init__(self, feat, beta=2.0, dim=-1):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(feat))
        self.dim = dim

    def forward(self, x):  # x [..., feat] when dim=-1
        if self.dim == -1:
            return self.beta * torch.sigmoid(self.slope * x)
        shape = [1] * x.dim(); shape[self.dim] = -1
        return self.beta * torch.sigmoid(self.slope.view(shape) * x)


class BLSTMMask(nn.Module, STFTMixin):
    def __init__(self, n_fft=512, hop=256, hidden=256, layers=2, beta=1.2, compress=0.3):
        super().__init__()
        self.setup_stft(n_fft, hop, compress)
        b = n_fft // 2 + 1
        self.lstm = nn.LSTM(b, hidden, layers, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(2 * hidden, 300)
        self.fc2 = nn.Linear(300, b)
        self.act = LearnableSigmoid(b, beta)

    def forward(self, wave):
        X = self.stft(wave)                        # [B, F, T]
        cm, ph = self.compress_spec(X)
        h, _ = self.lstm(cm.transpose(1, 2))       # [B, T, 2H]
        mask = self.act(self.fc2(F.leaky_relu(self.fc1(h)))).transpose(1, 2)
        cm_e = cm * mask
        Y = self.decompress(cm_e, ph)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm_e, pha=ph, spec=Y)


# ----------------------------------------------------------------------------- 3. MP-SENet-lite
def _pad2d(k, d=(1, 1)):
    return (int((k[0] * d[0] - d[0]) / 2), int((k[1] * d[1] - d[1]) / 2))


class DenseBlock(nn.Module):
    def __init__(self, c, depth=4, k=(3, 3)):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            d = (2 ** i, 1)
            self.layers.append(nn.Sequential(
                nn.Conv2d(c * (i + 1), c, k, dilation=d, padding=_pad2d(k, d)),
                nn.InstanceNorm2d(c, affine=True), nn.PReLU(c)))

    def forward(self, x):
        skip = x
        for layer in self.layers:
            x = layer(skip)
            skip = torch.cat([x, skip], 1)
        return x


class FFN(nn.Module):
    def __init__(self, d, mult=4, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(d * mult, d), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d, expansion=2, k=31, drop=0.0):
        super().__init__()
        inner = d * expansion
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, inner * 2, 1)
        self.dw = nn.Conv1d(inner, inner, k, padding=k // 2, groups=inner)
        self.bn = nn.BatchNorm1d(inner)
        self.pw2 = nn.Conv1d(inner, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):  # [N, L, d]
        x = self.ln(x).transpose(1, 2)
        x = F.glu(self.pw1(x), dim=1)
        x = F.silu(self.bn(self.dw(x)))
        return self.drop(self.pw2(x).transpose(1, 2))


class Conformer(nn.Module):
    def __init__(self, d, heads=4, ffm=4, k=31, drop=0.1):
        super().__init__()
        self.ff1, self.ff2 = FFN(d, ffm, drop), FFN(d, ffm, drop)
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.conv = ConvModule(d, 2, k, drop)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        h = self.ln_att(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.ln_out(x)


class TSBlock(nn.Module):
    def __init__(self, d, heads=4, ffm=4, k=31, drop=0.1):
        super().__init__()
        self.tc = Conformer(d, heads, ffm, k, drop)
        self.fc = Conformer(d, heads, ffm, k, drop)

    def forward(self, x):  # [B, C, T, F]
        b, c, t, f = x.shape
        x = x.permute(0, 3, 2, 1).reshape(b * f, t, c)
        x = self.tc(x) + x
        x = x.reshape(b, f, t, c).permute(0, 2, 1, 3).reshape(b * t, f, c)
        x = self.fc(x) + x
        return x.reshape(b, t, f, c).permute(0, 3, 1, 2)


class MPSENetLite(nn.Module, STFTMixin):
    """Magnitude-mask + explicit phase decoder (Lu et al., MP-SENet, Interspeech 2023), scaled down."""

    def __init__(self, n_fft=512, hop=256, c=32, blocks=4, depth=4, beta=2.0, compress=0.3,
                 heads=4, ffm=4, k=31, drop=0.1):
        super().__init__()
        self.setup_stft(n_fft, hop, compress)
        fb = n_fft // 2 + 1
        self.enc_in = nn.Sequential(nn.Conv2d(2, c, 1), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.enc_db = DenseBlock(c, depth)
        self.enc_down = nn.Sequential(nn.Conv2d(c, c, (1, 3), (1, 2)), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.ts = nn.ModuleList([TSBlock(c, heads, ffm, k, drop) for _ in range(blocks)])
        self.m_db = DenseBlock(c, depth)
        self.m_up = nn.Sequential(nn.ConvTranspose2d(c, c, (1, 3), (1, 2)), nn.Conv2d(c, 1, 1),
                                  nn.InstanceNorm2d(1, affine=True), nn.PReLU(1), nn.Conv2d(1, 1, 1))
        self.m_act = LearnableSigmoid(fb, beta)
        self.p_db = DenseBlock(c, depth)
        self.p_up = nn.Sequential(nn.ConvTranspose2d(c, c, (1, 3), (1, 2)), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.p_r = nn.Conv2d(c, 1, 1)
        self.p_i = nn.Conv2d(c, 1, 1)

    def forward(self, wave):
        X = self.stft(wave)                       # [B, F, T]
        cm, ph = self.compress_spec(X)
        x = torch.stack([cm, ph], 1).transpose(2, 3)   # [B, 2, T, F]
        x = self.enc_down(self.enc_db(self.enc_in(x)))
        for blk in self.ts:
            x = blk(x)
        m = self.m_up(self.m_db(x))[:, 0]           # [B, T, F]
        m = self.m_act(m).transpose(1, 2)           # [B, F, T]
        p = self.p_up(self.p_db(x))
        pha = torch.atan2(self.p_i(p), self.p_r(p))[:, 0].transpose(1, 2)
        cm_e = cm * m
        Y = self.decompress(cm_e, pha)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm_e, pha=pha, spec=Y)


# ----------------------------------------------------------------------------- 4. DPCRN-lite (complex mask)
class DPRNNBlock(nn.Module):
    def __init__(self, c, f, hidden=64):
        super().__init__()
        self.intra = nn.LSTM(c, hidden, batch_first=True, bidirectional=True)
        self.intra_fc = nn.Linear(2 * hidden, c)
        self.intra_ln = nn.LayerNorm([f, c])
        self.inter = nn.LSTM(c, 2 * hidden, batch_first=True)
        self.inter_fc = nn.Linear(2 * hidden, c)
        self.inter_ln = nn.LayerNorm([f, c])

    def forward(self, x):  # [B, C, T, F]
        b, c, t, f = x.shape
        h = x.permute(0, 2, 3, 1)                      # [B, T, F, C]
        y = self.intra(h.reshape(b * t, f, c))[0]
        y = self.intra_ln(self.intra_fc(y).reshape(b, t, f, c))
        h = h + y
        z = h.permute(0, 2, 1, 3).reshape(b * f, t, c)
        z = self.inter_fc(self.inter(z)[0]).reshape(b, f, t, c).permute(0, 2, 1, 3)
        h = h + self.inter_ln(z)
        return h.permute(0, 3, 1, 2)


class DPCRNLite(nn.Module, STFTMixin):
    """Le et al., DPCRN (Interspeech 2021) style: conv encoder over frequency, dual-path RNN, deconv decoder, complex mask."""

    def __init__(self, n_fft=512, hop=256, chans=(32, 32, 32, 64, 128), hidden=64, blocks=2, compress=0.3):
        super().__init__()
        self.setup_stft(n_fft, hop, compress)
        fb = n_fft // 2 + 1
        ks = [(2, 5), (2, 3), (2, 3), (2, 3), (2, 3)]
        st = [(1, 2), (1, 2), (1, 1), (1, 1), (1, 1)]
        self.enc, self.dec = nn.ModuleList(), nn.ModuleList()
        cin, f = 3, fb
        self.fs = [f]
        for c, k, s in zip(chans, ks, st):
            self.enc.append(nn.Sequential(nn.Conv2d(cin, c, k, s, padding=(0, k[1] // 2)), nn.BatchNorm2d(c), nn.PReLU(c)))
            f = (f + 2 * (k[1] // 2) - k[1]) // s[1] + 1
            self.fs.append(f)
            cin = c
        self.dp = nn.ModuleList([DPRNNBlock(cin, f, hidden) for _ in range(blocks)])
        outs = list(chans[:-1])[::-1] + [2]
        for i, (c, k, s) in enumerate(zip(outs, ks[::-1], st[::-1])):
            cin_d = chans[::-1][i] * 2
            last = i == len(outs) - 1
            layers = [nn.ConvTranspose2d(cin_d, c, k, s, padding=(0, k[1] // 2))]
            if not last:
                layers += [nn.BatchNorm2d(c), nn.PReLU(c)]
            self.dec.append(nn.Sequential(*layers))

    def forward(self, wave):
        X = self.stft(wave)                     # [B, F, T]
        cm, ph = self.compress_spec(X)
        xr, xi = cm * torch.cos(ph), cm * torch.sin(ph)
        x = torch.stack([xr, xi, cm], 1).transpose(2, 3)   # [B, 3, T, F]
        skips = []
        T = x.shape[2]
        for layer in self.enc:
            x = F.pad(x, (0, 0, 1, 0))          # causal pad in time
            x = layer(x)
            skips.append(x)
        for blk in self.dp:
            x = blk(x)
        for i, layer in enumerate(self.dec):
            x = torch.cat([x, skips[-1 - i]], 1)
            x = layer(x)[:, :, :-1]             # trim the extra frame from the causal kernel
            f_target = self.fs[-2 - i]
            if x.shape[-1] > f_target:
                x = x[..., :f_target]
            elif x.shape[-1] < f_target:
                x = F.pad(x, (0, f_target - x.shape[-1]))
        mr, mi = x[:, 0].transpose(1, 2), x[:, 1].transpose(1, 2)   # [B, F, T]
        er = xr * mr - xi * mi
        ei = xr * mi + xi * mr
        cm_e = torch.sqrt(er ** 2 + ei ** 2 + 1e-9)
        pha = torch.atan2(ei + 1e-9 * 0, er)
        Y = self.decompress(cm_e, pha)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm_e, pha=pha, spec=Y)


def build(name, **kw):
    return dict(cnn=MaskCNN, blstm=BLSTMMask, mpsenet=MPSENetLite, dpcrn=DPCRNLite)[name](**kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- 5. Frame-level Conformer/Transformer mask
class FrameConformer(nn.Module, STFTMixin):
    """Frequency bins as features, sequence over time frames. Matmul-dense -> efficient on CPU.

    phase=True adds a per-bin phase-rotation head (MP-SENet-like explicit phase, but residual to the noisy phase).
    """

    def __init__(self, n_fft=512, hop=256, d=256, layers=4, heads=4, ffm=4, k=15, drop=0.0, beta=2.0, compress=0.3,
                 phase=False, ncls=0, film=False):
        super().__init__()
        self.setup_stft(n_fft, hop, compress)
        fb = n_fft // 2 + 1
        self.fb, self.phase, self.ncls, self.film = fb, phase, ncls, film
        self.inp = nn.Sequential(nn.Linear(fb, d), nn.LayerNorm(d))
        self.blocks = nn.ModuleList([Conformer(d, heads, ffm, k, drop) for _ in range(layers)])
        self.out = nn.Linear(d, fb)
        self.act = LearnableSigmoid(fb, beta)
        if phase:
            self.pout = nn.Linear(d, 2 * fb)
            nn.init.zeros_(self.pout.weight); nn.init.zeros_(self.pout.bias)
        if ncls:
            # noise-type head on the utterance-mean of the middle features; FiLM feeds the predicted type back
            self.cls_at = max(1, layers // 2)
            self.cls = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ncls))
            if film:
                self.emb = nn.Linear(ncls, 2 * d)
                nn.init.zeros_(self.emb.weight); nn.init.zeros_(self.emb.bias)

    def forward(self, wave):
        X = self.stft(wave)
        cm, ph = self.compress_spec(X)
        h = self.inp(cm.transpose(1, 2))
        logits = None
        for i, b in enumerate(self.blocks):
            h = b(h)
            if self.ncls and i + 1 == self.cls_at:
                logits = self.cls(h.mean(1))
                if self.film:
                    g, bt = self.emb(torch.softmax(logits, -1)).unsqueeze(1).chunk(2, -1)
                    h = h * (1 + g) + bt
        mask = self.act(self.out(h)).transpose(1, 2)
        cm_e = cm * mask
        if self.phase:
            pr, pi = self.pout(h).transpose(1, 2).chunk(2, dim=1)
            ph = ph + torch.atan2(pi, 1.0 + pr)
        Y = self.decompress(cm_e, ph)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm_e, pha=ph, spec=Y, logits=logits)


# ----------------------------------------------------------------------------- 6. Band-split RNN (complex mask)
def band_edges(n_fft=512, sr=16000):
    """Bandwidths: 100 Hz up to 1 kHz, 200 Hz up to 4 kHz, 500 Hz up to 8 kHz (BSRNN-style)."""
    hz_per_bin = sr / n_fft
    edges_hz = list(range(0, 1000, 100)) + list(range(1000, 4000, 200)) + list(range(4000, 8000, 500)) + [8000]
    edges = sorted(set(int(round(e / hz_per_bin)) for e in edges_hz))
    edges[-1] = n_fft // 2 + 1
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


class BSRNN(nn.Module, STFTMixin):
    def __init__(self, n_fft=512, hop=256, N=64, layers=4, compress=0.3, bidir_time=True):
        super().__init__()
        self.setup_stft(n_fft, hop, compress)
        self.bands = band_edges(n_fft)
        K = len(self.bands)
        self.split = nn.ModuleList([nn.Sequential(nn.LayerNorm(2 * (b - a)), nn.Linear(2 * (b - a), N)) for a, b in self.bands])
        self.t_norm = nn.ModuleList([nn.GroupNorm(1, N) for _ in range(layers)])
        self.t_rnn = nn.ModuleList([nn.LSTM(N, N if bidir_time else 2 * N, batch_first=True, bidirectional=bidir_time) for _ in range(layers)])
        self.t_fc = nn.ModuleList([nn.Linear(2 * N, N) for _ in range(layers)])
        self.k_norm = nn.ModuleList([nn.GroupNorm(1, N) for _ in range(layers)])
        self.k_rnn = nn.ModuleList([nn.LSTM(N, N, batch_first=True, bidirectional=True) for _ in range(layers)])
        self.k_fc = nn.ModuleList([nn.Linear(2 * N, N) for _ in range(layers)])
        self.mask = nn.ModuleList([nn.Sequential(nn.GroupNorm(1, N), nn.Conv1d(N, 4 * N, 1), nn.Tanh(),
                                                 nn.Conv1d(4 * N, 4 * (b - a), 1), nn.GLU(dim=1)) for a, b in self.bands])
        self.K, self.N = K, N

    def forward(self, wave):
        X = self.stft(wave)                       # [B, F, T]
        cm, ph = self.compress_spec(X)
        xr, xi = cm * torch.cos(ph), cm * torch.sin(ph)
        B, Fq, T = cm.shape
        feats = []
        for (a, b), proj in zip(self.bands, self.split):
            z = torch.cat([xr[:, a:b], xi[:, a:b]], 1).transpose(1, 2)   # [B, T, 2w]
            feats.append(proj(z))                                         # [B, T, N]
        h = torch.stack(feats, 1)                 # [B, K, T, N]
        K, N = self.K, self.N
        for i in range(len(self.t_rnn)):
            z = self.t_norm[i](h.permute(0, 3, 1, 2).reshape(B, N, K * T)).reshape(B, N, K, T)
            z = z.permute(0, 2, 3, 1).reshape(B * K, T, N)
            z = self.t_fc[i](self.t_rnn[i](z)[0]).reshape(B, K, T, N)
            h = h + z
            z = self.k_norm[i](h.permute(0, 3, 1, 2).reshape(B, N, K * T)).reshape(B, N, K, T)
            z = z.permute(0, 3, 2, 1).reshape(B * T, K, N)
            z = self.k_fc[i](self.k_rnn[i](z)[0]).reshape(B, T, K, N).permute(0, 2, 1, 3)
            h = h + z
        mr, mi = [], []
        for k, ((a, b), head) in enumerate(zip(self.bands, self.mask)):
            m = head(h[:, k].transpose(1, 2))     # [B, 2w, T]
            w = b - a
            mr.append(m[:, :w]); mi.append(m[:, w:])
        mr, mi = torch.cat(mr, 1), torch.cat(mi, 1)   # [B, F, T]
        er = xr * mr - xi * mi
        ei = xr * mi + xi * mr
        cm_e = torch.sqrt(er ** 2 + ei ** 2 + 1e-9)
        pha = torch.atan2(ei, er + 1e-12)
        Y = self.decompress(cm_e, pha)
        return dict(wave=self.istft(Y, wave.shape[-1]), cmag=cm_e, pha=pha, spec=Y)


_REG = dict(cnn=MaskCNN, blstm=BLSTMMask, mpsenet=MPSENetLite, dpcrn=DPCRNLite, fconf=FrameConformer, bsrnn=BSRNN)


def build(name, **kw):  # noqa: F811  (overrides the earlier registry)
    return _REG[name](**kw)


# ----------------------------------------------------------------------------- Metric discriminator (CMGAN / MP-SENet style)
class MetricDiscriminator(nn.Module):
    """Predicts normalised PESQ of (enhanced, clean) compressed magnitudes; trained with real PESQ targets."""

    def __init__(self, dim=16):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers, cin = [], 2
        for mult in (1, 2, 4, 8):
            layers += [sn(nn.Conv2d(cin, dim * mult, 4, 2, 1, bias=False)), nn.InstanceNorm2d(dim * mult, affine=True), nn.PReLU(dim * mult)]
            cin = dim * mult
        self.conv = nn.Sequential(*layers, nn.AdaptiveMaxPool2d(1), nn.Flatten())
        self.fc = nn.Sequential(sn(nn.Linear(cin, dim * 4)), nn.Dropout(0.3), nn.PReLU(dim * 4), sn(nn.Linear(dim * 4, 1)))

    def forward(self, est_cmag, ref_cmag):  # [B, F, T] each
        h = self.conv(torch.stack([est_cmag, ref_cmag], 1))
        return 2.0 * torch.sigmoid(self.fc(h)).squeeze(-1)   # learnable-sigmoid-like output range (0, 2)
