import numpy as np, torch
from common import load_split, pesq_batch
torch.set_num_threads(8)
man, w = load_split("validation")
y = torch.from_numpy(w[:, 0]); s = torch.from_numpy(w[:, 1]); n = y - s
def run(nfft, hop):
    win = torch.hann_window(nfft)
    st = lambda x: torch.stft(x, nfft, hop, window=win, return_complex=True)
    ist = lambda X: torch.istft(X, nfft, hop, window=win, length=y.shape[-1])
    Y, S, N = st(y), st(s), st(n)
    eps = 1e-12
    out = {}
    out["mag_oracle(|S|,noisy phase)"] = ist(S.abs() * torch.exp(1j * Y.angle()))
    irm = torch.sqrt(S.abs()**2 / (S.abs()**2 + N.abs()**2 + eps))
    out["IRM"] = ist(irm * Y)
    out["Wiener S2/(S2+N2)"] = ist((S.abs()**2 / (S.abs()**2 + N.abs()**2 + eps)) * Y)
    psm = torch.clamp((S * Y.conj()).real / (Y.abs()**2 + eps), 0, 1)
    out["PSM clip[0,1]"] = ist(psm * Y)
    ratio = torch.clamp(S.abs() / (Y.abs() + eps), 0, 1)
    out["|S|/|Y| clip[0,1] (bounded mag mask)"] = ist(ratio * Y)
    for k, v in out.items():
        sc = pesq_batch(w[:, 1], v.numpy())
        print(f"nfft{nfft} hop{hop}  {k:40s} PESQ {np.nanmean(sc):.3f}")
for cfg in [(512, 128), (512, 256), (400, 100), (1024, 256)]:
    run(*cfg)
