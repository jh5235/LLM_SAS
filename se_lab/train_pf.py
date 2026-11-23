"""DL post-filter for the per-file DSP output (NOISEX-type noise): input = DSP output, target = clean.

Fine-tunes a speech model (e.g. the general Conformer) on (dsp, clean) pairs from gen_pf_data.py.
Validation = the NOISEX-92 validation files' DSP outputs (analysis/final_ind_val) -> PESQ vs clean.
"""
import argparse, copy, json, math, os, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", default="/root/pf_data/pf_data.npz")
p.add_argument("--init", required=True, help="run dir whose best.pt / config.json initialise the model")
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--val_every", type=int, default=500)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--seg", type=float, default=2.0)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--alpha", type=float, default=0.3)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--input", default="dsp", choices=["dsp", "noisy"])
p.add_argument("--out", required=True)
args = p.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from common import load_split, pesq_batch
from models import build

torch.set_num_threads(args.threads)
out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
D = np.load(args.data)
Xtr, Str = D[args.input], D["clean"]
man, V = load_split("validation")
nx = man.noise_collection.values == "NOISEX-92"
Fv = np.stack([sf.read(Path("analysis/final_ind_val") / Path(p_).name, dtype="float32")[0] for p_ in man.noisy_path[nx]])
Sv = V[nx, 1]
Xv = Fv if args.input == "dsp" else V[nx, 0]
base = float(np.mean(pesq_batch(Sv, Fv, procs=6)))
cfg = json.loads((Path(args.init) / "config.json").read_text())
model = build(cfg["model"], **json.loads(cfg["kw"]))
model.load_state_dict(torch.load(Path(args.init) / "best.pt", map_location="cpu"))
(out_dir / "config.json").write_text(json.dumps(dict(cfg, pf_args=vars(args)), indent=1))
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-2)
ema = copy.deepcopy(model)
for q in ema.parameters():
    q.requires_grad_(False)
rng = np.random.default_rng(0)
L = int(args.seg * 16000)


def batch():
    idx = rng.integers(0, len(Xtr), args.batch)
    o = rng.integers(0, Xtr.shape[1] - L + 1, args.batch)
    g = 10 ** (rng.uniform(-6, 6, args.batch) / 20)
    x = np.stack([Xtr[i, a:a + L] for i, a in zip(idx, o)]) * g[:, None]
    s = np.stack([Str[i, a:a + L] for i, a in zip(idx, o)]) * g[:, None]
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(s.astype(np.float32))


@torch.no_grad()
def val(net):
    net.eval()
    y = np.concatenate([net(torch.from_numpy(Xv[k:k + 16]))["wave"].numpy() for k in range(0, len(Xv), 16)])
    net.train()
    return float(np.nanmean(pesq_batch(Sv, y, procs=6))), y


v0, _ = val(model)
print(json.dumps(dict(dsp_alone=round(base, 4), init_model_on_input=round(v0, 4))), flush=True)
best = -1
for step in range(1, args.steps + 1):
    f = step / args.steps
    lr = args.lr * (f / 0.03 if f < 0.03 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (f - 0.03) / 0.97)))
    for gp in opt.param_groups:
        gp["lr"] = lr
    x, s = batch()
    out = model(x)
    St = model.stft(s); cm_t, ph_t = model.compress_spec(St)
    loss = (1 - args.alpha) * F.mse_loss(out["cmag"], cm_t) + args.alpha * F.mse_loss(
        torch.view_as_real(torch.polar(out["cmag"], out["pha"])), torch.view_as_real(torch.polar(cm_t, ph_t)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    dec = min(args.ema, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    if step % args.val_every == 0 or step == args.steps:
        v, y = val(ema)
        if v > best:
            best = v
            torch.save(ema.state_dict(), out_dir / "best.pt")
            np.save(out_dir / "val_out.npy", y)
        print(json.dumps(dict(step=step, loss=round(loss.item(), 5), val_noisex=round(v, 4), best=round(best, 4),
                              dsp_alone=round(base, 4))), flush=True)
