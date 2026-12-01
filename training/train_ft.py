"""MP-SENet fine-tuning for the hidden-noise task (derived from the official train.py).

Changes vs. official train.py
  * --init: start the generator from a pretrained checkpoint (default: weights/pretrained_dns/g_best_dns)
  * step budget (--max_steps), lr decayed every --decay_every steps, no tensorboard (log.jsonl)
  * --disc_warm N: first N steps only the PESQ metric discriminator is trained (DNS release has no discriminator)
  * --target_dir: optional training target (e.g. PESQ-shaped clean). The metric discriminator still uses
    PESQ(real clean, output), so the model learns what scores well against the real reference.
  * validation on full 3-s files of two sets: real Validation (164) and pseudo-babble (164);
    selection score = mean of the two PESQ-WB values -> g_best
The model code (models/) is untouched, so the pretrained weights keep their original semantics
(MultiheadAttention batch_first=False, as in the official training).
"""
import sys
from pathlib import Path as _P
REPO = _P(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "model"))   # MP-SENet code (env, dataset, models/)
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from joblib import Parallel, delayed
from pesq import pesq
from env import AttrDict
from dataset import mag_pha_stft, mag_pha_istft
from models.model import MPNet, phase_losses
from models.discriminator import MetricDiscriminator, batch_pesq

torch.backends.cudnn.benchmark = True


class PairSet(torch.utils.data.Dataset):
    def __init__(self, names, clean_dir, noisy_dir, target_dir, seg):
        self.names, self.cd, self.nd, self.td, self.seg = names, clean_dir, noisy_dir, target_dir or clean_dir, seg

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i] + ".wav"
        c = sf.read(os.path.join(self.cd, n), dtype="float32")[0]
        x = sf.read(os.path.join(self.nd, n), dtype="float32")[0]
        t = sf.read(os.path.join(self.td, n), dtype="float32")[0] if self.td != self.cd else c
        L = min(len(c), len(x), len(t))
        c, x, t = (torch.from_numpy(v[:L].copy()) for v in (c, x, t))
        k = torch.sqrt(L / (torch.sum(x ** 2) + 1e-8))
        c, x, t = c * k, x * k, t * k
        if L >= self.seg:
            o = random.randint(0, L - self.seg)
            c, x, t = c[o:o + self.seg], x[o:o + self.seg], t[o:o + self.seg]
        else:
            pad = (0, self.seg - L)
            c, x, t = F.pad(c, pad), F.pad(x, pad), F.pad(t, pad)
        return c, x, t


def load_eval(clean_dir, noisy_dir):
    files = sorted(f for f in os.listdir(noisy_dir) if f.lower().endswith(".wav"))
    def cpath(f):
        q = os.path.join(clean_dir, f)
        return q if os.path.isfile(q) else os.path.join(clean_dir, f.replace("_noisy", ""))
    return [(sf.read(cpath(f), dtype="float32")[0], sf.read(os.path.join(noisy_dir, f), dtype="float32")[0]) for f in files]


def _pesq(r, d):
    try:
        return float(pesq(16000, r.astype(np.float64), d.astype(np.float64), "wb"))
    except Exception:
        return float("nan")


@torch.no_grad()
def evaluate(gen, pairs, h, device):
    gen.eval()
    outs = []
    for c, x in pairs:
        x = torch.from_numpy(x).to(device)
        k = torch.sqrt(len(x) / (torch.sum(x ** 2) + 1e-8))
        m, p, _ = mag_pha_stft((x * k).unsqueeze(0), h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        mg, pg, _ = gen(m, p)
        y = mag_pha_istft(mg, pg, h.n_fft, h.hop_size, h.win_size, h.compress_factor) / k
        outs.append(y.squeeze(0).cpu().numpy()[:len(c)])
    gen.train()
    s = Parallel(n_jobs=16)(delayed(_pesq)(c, y) for (c, _), y in zip(pairs, outs))
    return float(np.nanmean(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="make_dataset.py output (clean/ noisy/ training.txt)")
    ap.add_argument("--target_dir", default="", help="training target dir (default: <data>/clean)")
    ap.add_argument("--val_clean", required=True); ap.add_argument("--val_noisy", required=True)
    ap.add_argument("--pb_clean", required=True); ap.add_argument("--pb_noisy", required=True)
    ap.add_argument("--config", default=str(REPO / "weights" / "pretrained_dns" / "config.json"))
    ap.add_argument("--init", default=str(REPO / "weights" / "pretrained_dns" / "g_best_dns"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--disc_warm", type=int, default=2000)
    ap.add_argument("--decay_every", type=int, default=1000)
    ap.add_argument("--lr_decay", type=float, default=0.99)
    ap.add_argument("--val_every", type=int, default=2500)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
    ap.add_argument("--lora_alpha", type=float, default=0.0, help="default 2*rank")
    ap.add_argument("--lora_norms", type=int, default=1, help="1: also train norm/bias/slope parameters")
    a = ap.parse_args()

    h = AttrDict(json.load(open(a.config)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), "model_config": h}, open(out / "run_args.json", "w"), indent=2)
    (out / "config.json").write_text(open(a.config).read())      # inference.py reads config next to the ckpt
    logf = open(out / "log.jsonl", "a")

    def log(d):
        print(json.dumps(d), flush=True); logf.write(json.dumps(d) + "\n"); logf.flush()

    torch.manual_seed(h.seed); random.seed(h.seed)
    device = torch.device("cuda:0")
    gen = MPNet(h).to(device)
    disc = MetricDiscriminator().to(device)
    gen.load_state_dict(torch.load(a.init, map_location=device)["generator"])   # pretrained weights first
    if a.lora:
        from lora import apply_lora, merged_state_dict
        n_l, n_tr, n_tot = apply_lora(gen, a.lora, a.lora_alpha or 2 * a.lora, bool(a.lora_norms))
        log({"lora_rank": a.lora, "adapted_layers": n_l, "trainable": n_tr, "base_params": n_tot})
    export = (lambda: merged_state_dict(gen)) if a.lora else gen.state_dict     # plain MPNet keys for inference.py
    optim_g = torch.optim.AdamW([q for q in gen.parameters() if q.requires_grad], a.lr, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(disc.parameters(), a.lr, betas=[h.adam_b1, h.adam_b2])
    steps, best = 0, -1.0
    resume = out / "last.pt"
    if resume.is_file():
        st = torch.load(resume, map_location=device)
        gen.load_state_dict(st["generator"]); disc.load_state_dict(st["discriminator"])
        optim_g.load_state_dict(st["optim_g"]); optim_d.load_state_dict(st["optim_d"])
        steps, best = st["steps"], st["best"]
        log({"resume": steps, "best": best})
    for g in optim_g.param_groups + optim_d.param_groups:
        g["lr"] = a.lr * a.lr_decay ** (steps // a.decay_every)

    names = [l.split("|")[0] for l in open(os.path.join(a.data, "training.txt")) if l.strip()]
    ds = PairSet(names, os.path.join(a.data, "clean"), os.path.join(a.data, "noisy"), a.target_dir, h.segment_size)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=True)
    val = load_eval(a.val_clean, a.val_noisy)
    pb = load_eval(a.pb_clean, a.pb_noisy)
    if steps == 0:
        v0, p0 = evaluate(gen, val, h, device), evaluate(gen, pb, h, device)
        log({"step": 0, "val_pesq": v0, "pb_pesq": p0, "score": (v0 + p0) / 2})

    one = torch.ones(a.batch, device=device)
    t0 = time.time()
    gen.train(); disc.train()
    while steps < a.max_steps:
        for clean, noisy, target in dl:
            clean, noisy, target = (v.to(device, non_blocking=True) for v in (clean, noisy, target))
            clean_mag, _, _ = mag_pha_stft(clean, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            tgt_mag, tgt_pha, tgt_com = mag_pha_stft(target, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            noisy_mag, noisy_pha, _ = mag_pha_stft(noisy, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            warm = steps < a.disc_warm
            with torch.set_grad_enabled(not warm):
                # one sample per generator call: with batch_first=False the official blocks attend across the batch
                # dimension, so batch 1 keeps training identical to (batch-1) inference and avoids the B^2 memory
                gs = [gen(noisy_mag[i:i + 1], noisy_pha[i:i + 1]) for i in range(noisy_mag.size(0))]
                mag_g, pha_g, com_g = (torch.cat(z, 0) for z in zip(*gs))
                audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                mag_g_hat, _, com_g_hat = mag_pha_stft(audio_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            score = batch_pesq(list(clean.cpu().numpy()), list(audio_g.detach().cpu().numpy()))
            optim_d.zero_grad()
            loss_d = F.mse_loss(one, disc(clean_mag, clean_mag).flatten())
            if score is not None:
                loss_d = loss_d + F.mse_loss(score.to(device), disc(clean_mag, mag_g_hat.detach()).flatten())
            loss_d.backward(); optim_d.step()

            rec = {}
            if not warm:
                optim_g.zero_grad()
                loss_mag = F.mse_loss(tgt_mag, mag_g)
                ip, gd, iaf = phase_losses(tgt_pha, pha_g)
                loss_pha = ip + gd + iaf
                loss_com = F.mse_loss(tgt_com, com_g) * 2
                loss_stft = F.mse_loss(com_g, com_g_hat) * 2
                loss_time = F.l1_loss(target, audio_g)
                loss_metric = F.mse_loss(disc(clean_mag, mag_g_hat).flatten(), one)
                loss_g = loss_mag * 0.9 + loss_pha * 0.3 + loss_com * 0.1 + loss_stft * 0.1 + loss_metric * 0.05 + loss_time * 0.2
                loss_g.backward(); optim_g.step()
                rec = {"g": loss_g.item(), "mag": loss_mag.item(), "pha": loss_pha.item(), "metric": loss_metric.item()}
            steps += 1
            if steps % a.decay_every == 0:
                for g in optim_g.param_groups + optim_d.param_groups:
                    g["lr"] *= a.lr_decay
            if steps % a.log_every == 0:
                log({"step": steps, "d": loss_d.item(), **rec,
                     "batch_pesq": None if score is None else float(score.mean() * 3.5 + 1),
                     "s_per_step": (time.time() - t0) / a.log_every, "lr": optim_g.param_groups[0]["lr"]})
                t0 = time.time()
            if steps % a.val_every == 0 or steps == a.max_steps:
                v, p = evaluate(gen, val, h, device), evaluate(gen, pb, h, device)
                sc = (v + p) / 2
                torch.save({"generator": export()}, out / f"g_{steps:08d}")
                if sc > best:
                    best = sc
                    torch.save({"generator": export()}, out / "g_best")
                torch.save({"generator": gen.state_dict(), "discriminator": disc.state_dict(), "optim_g": optim_g.state_dict(),
                            "optim_d": optim_d.state_dict(), "steps": steps, "best": best}, resume)
                log({"step": steps, "val_pesq": v, "pb_pesq": p, "score": sc, "best": best})
                t0 = time.time()
            if steps >= a.max_steps:
                break
    log({"done": steps, "best": best})


if __name__ == "__main__":
    main()
