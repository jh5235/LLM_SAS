"""Training-step throughput of candidate models on this CPU (forward + backward + Adam step)."""
import sys, time, json
import torch
from models import build, n_params

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 8
torch.set_num_threads(threads)
torch.manual_seed(0)
B, L = 8, 32000  # 8 random 2-second crops per step

configs = [
    ("cnn", dict(n_fft=512, hop=128)),
    ("blstm", dict(n_fft=512, hop=256, hidden=256)),
    ("dpcrn", dict(n_fft=512, hop=256)),
    ("dpcrn", dict(n_fft=512, hop=128)),
    ("mpsenet", dict(n_fft=512, hop=256, c=16, blocks=2)),
    ("mpsenet", dict(n_fft=512, hop=256, c=32, blocks=2)),
    ("mpsenet", dict(n_fft=512, hop=256, c=32, blocks=4)),
    ("mpsenet", dict(n_fft=512, hop=256, c=48, blocks=4)),
    ("mpsenet", dict(n_fft=512, hop=128, c=32, blocks=4)),
]
only = sys.argv[2:] if len(sys.argv) > 2 else None
x = torch.randn(B, L) * 0.1
for name, kw in configs:
    if only and name not in only:
        continue
    m = build(name, **kw)
    opt = torch.optim.Adam(m.parameters(), 1e-4)
    times = []
    for it in range(5):
        t = time.perf_counter()
        out = m(x)
        loss = (out["wave"] - x).abs().mean() + out["cmag"].mean()
        opt.zero_grad(); loss.backward(); opt.step()
        times.append(time.perf_counter() - t)
    step = sorted(times[1:])[len(times[1:]) // 2]
    # one epoch = 1296 clips x 3 s = 3888 s audio; a step covers B*L/16000 s
    epoch_s = step * 3888 / (B * L / 16000)
    print(json.dumps(dict(model=name, **kw, params=n_params(m), step_s=round(step, 3),
                          epoch_min=round(epoch_s / 60, 1), threads=threads)), flush=True)
