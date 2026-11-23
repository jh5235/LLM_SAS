import sys, time, json, torch
from models import build, n_params
torch.manual_seed(0)
B, L = 8, 32000
x = torch.randn(B, L) * 0.1
configs = [
    ("blstm", dict(n_fft=512, hop=256, hidden=256)),
    ("blstm", dict(n_fft=512, hop=128, hidden=256)),
    ("blstm", dict(n_fft=512, hop=256, hidden=384, layers=3)),
    ("fconf", dict(n_fft=512, hop=256, d=256, layers=4)),
    ("fconf", dict(n_fft=512, hop=128, d=256, layers=4)),
    ("fconf", dict(n_fft=512, hop=256, d=384, layers=6)),
    ("bsrnn", dict(n_fft=512, hop=256, N=48, layers=4)),
    ("bsrnn", dict(n_fft=512, hop=256, N=64, layers=6)),
]
for th in [int(t) for t in sys.argv[1].split(",")]:
    torch.set_num_threads(th)
    for name, kw in configs:
        m = build(name, **kw); opt = torch.optim.Adam(m.parameters(), 1e-4)
        ts = []
        for it in range(4):
            t = time.perf_counter(); out = m(x)
            loss = (out["wave"] - x).abs().mean() + out["cmag"].mean()
            opt.zero_grad(); loss.backward(); opt.step(); ts.append(time.perf_counter() - t)
            if ts[-1] > 20: break
        step = min(ts[1:]) if len(ts) > 1 else ts[0]
        print(json.dumps(dict(model=name, **kw, params=n_params(m), step_s=round(step, 3),
                              epoch_min=round(step * 3888 / (B * L / 16000) / 60, 2), threads=th)), flush=True)
