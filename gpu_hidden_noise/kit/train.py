"""Step-budgeted training with on-the-fly remixing of train speech x train noise.

- picks the checkpoint with the best validation PESQ-WB (all 164 files, EMA weights when --ema > 0)
- resumable: everything needed to continue is saved to <out>/ckpt.pt at every validation (laptop reboots/sleeps)
- optional metric discriminator (CMGAN/MP-SENet style: real PESQ of each batch is the discriminator target)
"""
import argparse, copy, json, math, os, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="fconf")
p.add_argument("--kw", default="{}")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--steps", type=int, default=20000, help="optimizer steps of the cosine schedule")
p.add_argument("--max_hours", type=float, default=48.0, help="safety stop (compute time, not wall clock)")
p.add_argument("--val_every", type=int, default=1000)
p.add_argument("--val_batch", type=int, default=16)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--seg", type=float, default=2.0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr_end", type=float, default=0.03, help="final lr as a fraction of --lr")
p.add_argument("--warm", type=float, default=0.02)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--dm", type=float, default=0.75, help="probability of a re-mixed example (else an original pair)")
p.add_argument("--snr_jitter", type=float, default=2.5)
p.add_argument("--gain_db", type=float, default=6.0)
p.add_argument("--alpha", type=float, default=0.3, help="weight of the compressed-complex term")
p.add_argument("--cls_w", type=float, default=0.1, help="weight of the noise-type cross-entropy (models with ncls)")
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--metric", type=float, default=0.0, help="weight of the metric-discriminator loss (0=off)")
p.add_argument("--metric_from", type=int, default=0, help="step from which the metric loss is used")
p.add_argument("--d_lr", type=float, default=5e-4)
p.add_argument("--init", default="", help="state_dict to start from (fine-tuning)")
p.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
p.add_argument("--lora_alpha", type=float, default=0.0, help="LoRA alpha (default 2*rank)")
p.add_argument("--lora_norms", type=int, default=0, help="1: also train norm/bias/slope parameters")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--target_shape", type=int, default=0, help="1: target = PESQ-shaped clean (hp400 + shelf625), output gated at validation")
p.add_argument("--babble", type=float, default=0.0, help="probability that a remixed example uses synthetic babble (3-8 talkers from speaker pool A)")
p.add_argument("--collection", default="", help="restrict noise/pairs to one noise_collection (e.g. NOISEX-92)")
p.add_argument("--pesq_procs", type=int, default=6)
p.add_argument("--out", required=True)
args = p.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
import numpy as np
import torch
import torch.nn.functional as F
import common
from common import load_split, pesq_batch
from models import build, n_params, MetricDiscriminator
from shaping import shape, gate

torch.set_num_threads(args.threads)
out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "log.jsonl", "a")


def log(d):
    print(json.dumps(d), flush=True)
    log_f.write(json.dumps(d) + "\n"); log_f.flush()


# ----------------------------------------------------------------------------- data
man, W = load_split("train")
vman, V = load_split("validation")
if args.collection:   # a specialist is selected on the validation files of its own noise collection
    V = V[vman.noise_collection.values == args.collection]
clean_tr = W[:, 1].copy()
noise_tr = W[:, 0] - W[:, 1]
del W
pool = np.arange(len(man)) if not args.collection else np.flatnonzero(man.noise_collection.values == args.collection)
_spk = man.segment_id.str.slice(0, 10).values
_poolA = np.flatnonzero(np.isin(_spk, sorted(set(_spk))[:-10]))      # the last 10 speakers are kept for evaluation babble
e_clean = (clean_tr.astype(np.float64) ** 2).sum(1)
e_noise = (noise_tr.astype(np.float64) ** 2).sum(1) + 1e-12
snrs = man.target_snr_db.values.astype(np.float64)[pool]
codes = sorted(man.noise_code.unique())
code_idx = man.noise_code.map({c: k for k, c in enumerate(codes)}).values.astype(np.int64)
N, Lfull = clean_tr.shape
L = int(args.seg * 16000)
pesq_batch(V[:2, 1], V[:2, 0], procs=args.pesq_procs)  # fork the PESQ workers before torch starts its threads


def make_batch(rng, B):
    X = np.empty((B, L), np.float32); S = np.empty((B, L), np.float32); Y = np.empty(B, np.int64)
    for b in range(B):
        if rng.random() < args.dm:
            i, j = rng.integers(N), pool[rng.integers(len(pool))]
            snr = rng.choice(snrs) + rng.uniform(-args.snr_jitter, args.snr_jitter)
            g = math.sqrt(e_clean[i] / (e_noise[j] * 10 ** (snr / 10)))   # SNR over the full 3-s segments, like the data
            oi, oj = rng.integers(0, Lfull - L + 1), rng.integers(0, Lfull - L + 1)
            s = clean_tr[i, oi:oi + L]
            if args.babble and rng.random() < args.babble:
                k = rng.integers(3, 9); nz = np.zeros(L)
                for jj in rng.choice(_poolA[_spk[_poolA] != _spk[i]], k, replace=False):
                    o2 = rng.integers(0, Lfull - L + 1); seg = clean_tr[jj, o2:o2 + L].astype(np.float64)
                    nz += seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9)
                g = math.sqrt(e_clean[i] * L / Lfull / (np.sum(nz ** 2) * 10 ** (snr / 10)))
                x = s + g * nz; Y[b] = 0
            else:
                x = s + g * noise_tr[j, oj:oj + L]; Y[b] = code_idx[j]
        else:
            i = pool[rng.integers(len(pool))]; o = rng.integers(0, Lfull - L + 1)
            s = clean_tr[i, o:o + L]; x = s + noise_tr[i, o:o + L]; Y[b] = code_idx[i]
        gain = 10 ** (rng.uniform(-args.gain_db, args.gain_db) / 20)
        peak = np.abs(x).max() * gain
        if peak > 0.99:
            gain *= 0.99 / peak
        X[b] = x * gain; S[b] = s * gain
        if args.target_shape:
            S[b] = shape(S[b], use_gate=False)
    return torch.from_numpy(X), torch.from_numpy(S), torch.from_numpy(Y)


# ----------------------------------------------------------------------------- model / optim
torch.manual_seed(args.seed)
model = build(args.model, **json.loads(args.kw))
if args.init:
    sd = torch.load(args.init, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log(dict(init=args.init, missing=missing, unexpected=unexpected))
if args.lora:
    from lora import apply_lora
    _n, _tr, _tot = apply_lora(model, args.lora, args.lora_alpha or 2 * args.lora, bool(args.lora_norms))
    log(dict(lora_rank=args.lora, adapted_layers=_n, trainable=_tr, base_params=_tot))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(DEV)
opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)
ema = copy.deepcopy(model) if args.ema > 0 else None
if ema is not None:
    for q in ema.parameters():
        q.requires_grad_(False)
disc = MetricDiscriminator().to(DEV) if args.metric > 0 else None
d_opt = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.8, 0.99)) if disc is not None else None

state = dict(step=0, compute_s=0.0, best=-1.0, hist=[])
rng = np.random.default_rng(args.seed)
ck = out_dir / "ckpt.pt"
if ck.is_file():
    c = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
    if ema is not None and c.get("ema") is not None:
        ema.load_state_dict(c["ema"])
    if disc is not None and c.get("disc") is not None:
        disc.load_state_dict(c["disc"]); d_opt.load_state_dict(c["d_opt"])
    state = c["state"]
    rng = np.random.default_rng(args.seed + 7919 * state["step"])
    torch.manual_seed(args.seed + state["step"])
    log(dict(resumed_from_step=state["step"], best=state["best"]))
else:
    cfg = dict(vars(args), params=n_params(model), codes=codes)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    log(cfg)


def export_state(net):
    """Weights with the same keys as the plain model (LoRA updates merged)."""
    if args.lora:
        from lora import merged_state_dict
        return merged_state_dict(net)
    return net.state_dict()


def lr_at(step):
    f = step / max(1, args.steps)
    if f < args.warm:
        return args.lr * f / args.warm
    t = min(1.0, (f - args.warm) / (1 - args.warm))
    return args.lr * (args.lr_end + (1 - args.lr_end) * 0.5 * (1 + math.cos(math.pi * t)))


def loss_fn(out, clean):
    S = model.stft(clean)
    cm_t, ph_t = model.compress_spec(S)
    mag = F.mse_loss(out["cmag"], cm_t)
    com = F.mse_loss(torch.view_as_real(torch.polar(out["cmag"], out["pha"])),
                     torch.view_as_real(torch.polar(cm_t, ph_t)))
    return (1 - args.alpha) * mag + args.alpha * com, cm_t


@torch.no_grad()
def enhance_val(net):
    net.eval()
    est = np.concatenate([net(torch.from_numpy(V[k:k + args.val_batch, 0]).to(DEV))["wave"].cpu().numpy() for k in range(0, len(V), args.val_batch)])
    net.train()
    if args.target_shape:
        est = np.stack([gate(e) for e in est])
    return est


def ema_update():
    dec = min(args.ema, (1 + state["step"]) / (10 + state["step"]))   # warm-up so early EMA is not stuck at init
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def save_ckpt():
    tmp = out_dir / "ckpt.tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), ema=ema.state_dict() if ema is not None else None,
                    disc=disc.state_dict() if disc is not None else None,
                    d_opt=d_opt.state_dict() if d_opt is not None else None, state=state), tmp)
    tmp.replace(ck)


tl, tn, t_last = 0.0, 0, time.time()
while state["step"] < args.steps and state["compute_s"] < args.max_hours * 3600:
    t0 = time.time()
    for gparam in opt.param_groups:
        gparam["lr"] = lr_at(state["step"])
    x, s, yl = make_batch(rng, args.batch)
    x, s, yl = x.to(DEV), s.to(DEV), yl.to(DEV)
    out = model(x)
    loss, cm_t = loss_fn(out, s)
    if out.get("logits") is not None:
        loss = loss + args.cls_w * F.cross_entropy(out["logits"], yl)
    if disc is not None and state["step"] >= args.metric_from:
        q = np.array(pesq_batch(s.cpu().numpy(), out["wave"].detach().cpu().numpy(), procs=args.pesq_procs))
        ok = np.isfinite(q)
        if ok.any():
            qt = torch.from_numpy(((q[ok] - 1.0) / 3.5).astype(np.float32)).to(DEV)
            idx = torch.from_numpy(np.flatnonzero(ok)).to(DEV)
            d_loss = F.mse_loss(disc(cm_t[idx], cm_t[idx]), torch.ones(len(idx), device=DEV)) + \
                F.mse_loss(disc(out["cmag"].detach()[idx], cm_t[idx]), qt)
            d_opt.zero_grad(); d_loss.backward(); d_opt.step()
        loss = loss + args.metric * F.mse_loss(disc(out["cmag"], cm_t), torch.ones(len(s), device=DEV))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    if ema is not None:
        ema_update()
    state["step"] += 1
    dt = time.time() - t0
    state["compute_s"] += min(dt, 60.0)     # a laptop sleep must not eat the budget
    tl += loss.item(); tn += 1
    if state["step"] % args.val_every == 0 or state["step"] >= args.steps:
        net = ema if ema is not None else model
        vp = float(np.nanmean(pesq_batch(V[:, 1], enhance_val(net), procs=args.pesq_procs)))
        if vp > state["best"]:
            state["best"] = vp
            torch.save(export_state(net), out_dir / "best.pt")
        rec = dict(step=state["step"], hours=round(state["compute_s"] / 3600, 3), loss=round(tl / max(1, tn), 5),
                   val_pesq=round(vp, 4), best=round(state["best"], 4), lr=opt.param_groups[0]["lr"],
                   s_per_step=round((time.time() - t_last) / max(1, tn), 3))
        state["hist"].append(rec)
        log(rec)
        save_ckpt()
        tl, tn, t_last = 0.0, 0, time.time()

torch.save(export_state(ema if ema is not None else model), out_dir / "last.pt")
log(dict(done=True, best=state["best"], steps=state["step"]))
