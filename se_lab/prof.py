import sys, time, torch
from models import build
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 8)
name = sys.argv[1]
kw = dict(mpsenet=dict(n_fft=512, hop=256, c=16, blocks=2), dpcrn=dict(n_fft=512, hop=256))[name]
m = build(name, **kw); x = torch.randn(8, 32000) * 0.1
opt = torch.optim.Adam(m.parameters(), 1e-4)
def step():
    out = m(x); loss = (out["wave"] - x).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
step()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU]) as p:
    t=time.perf_counter(); step(); print('step', time.perf_counter()-t)
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))
