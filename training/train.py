"""Predictor 파인튜닝. 학습=외부 공개 데이터, 검증=과제 train, 테스트=과제 validation(학습 끝에 한 번)."""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import FS, HERE, evaluate, load_model, read_set
from shaping import shape  # 00_git(MP-SENet B_shaped)의 PESQ 성형 필터
from model.loss_factory import HybridLoss


def list_audio(dirs):
    files = [os.path.join(r, n) for d in dirs for r, _, names in os.walk(d)
             for n in names if n.lower().endswith((".wav", ".flac"))]
    if not files:
        raise SystemExit(f"오디오 파일이 없습니다: {dirs}")
    return sorted(files)


def read_crop(path, length):
    """무작위 구간을 읽는다. 짧으면 반복해 채운다."""
    info = sf.info(path)
    need = math.ceil(length * info.samplerate / FS)
    start = random.randint(0, max(0, info.frames - need))
    x, fs = sf.read(path, start=start, frames=need, dtype="float32", always_2d=True)
    x = x[:, 0]
    if fs != FS:
        x = soxr.resample(x, fs, FS)
    if len(x) < length:
        x = np.tile(x, math.ceil(length / max(1, len(x))))
    return x[:length].astype("float32")


class Mixer(Dataset):
    """매번 새로 섞는다. 과제 데이터와 같은 규칙: 음성 피크 0.8, 전체 구간 SNR, 피크 0.98 제한."""

    def __init__(self, speech, noise, n, length, snr_lo, snr_hi, known=(), known_ratio=0.5,
                 speech2=(), speech2_ratio=0.0, babble_ratio=0.0, shape_target=False):
        self.shape_target = shape_target
        self.speech, self.noise, self.n = speech, noise, n
        self.known, self.known_ratio = list(known), known_ratio
        self.speech2, self.speech2_ratio = list(speech2), speech2_ratio
        self.babble_ratio = babble_ratio
        self.length, self.snr = length, (snr_lo, snr_hi)

    def babble(self):
        """음성 풀(self.speech)에서 3~7명을 같은 크기로 겹쳐 babble 잡음을 만든다."""
        out = np.zeros(self.length, "float32")
        for _ in range(random.randint(3, 7)):
            x = read_crop(random.choice(self.speech), self.length)
            out += x / (np.sqrt(np.mean(x ** 2)) + 1e-4)
        return out

    def noise_sample(self):
        r = random.random()
        if r < self.babble_ratio:
            return self.babble()
        if self.known and r < self.babble_ratio + self.known_ratio:
            return read_crop(random.choice(self.known), self.length)
        return read_crop(random.choice(self.noise), self.length)

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
        for _try in range(20):
            sp = self.speech2 if self.speech2 and random.random() < self.speech2_ratio else self.speech
            s = read_crop(random.choice(sp), self.length)
            d = self.noise_sample()
            if rms(s) > 5e-3 and rms(d) > 1e-4:  # 무음 구간 제외
                break
        s = s * (0.8 / (np.abs(s).max() + 1e-8))
        g = rms(s) / ((rms(d) + 1e-8) * 10 ** (random.uniform(*self.snr) / 20))
        y = s + g * d
        scale = min(1.0, 0.98 / (np.abs(y).max() + 1e-8)) * 10 ** (random.uniform(-6, 0) / 20)
        t = shape(s, use_gate=False) if self.shape_target else s  # 성형 목표: hp400 + 625 Hz 위 -29 dB
        return torch.from_numpy((y * scale).astype("float32")), torch.from_numpy((t * scale).astype("float32"))


def quiet_loss(est, ref):
    """clean이 조용한 프레임(에너지 하위 60%)의 압축 크기 MSE."""
    w = torch.hann_window(512, device=ref.device)
    mag = lambda a: torch.stft(a, 512, 256, window=w, return_complex=True).abs().clamp(1e-12)
    E, R = mag(est), mag(ref)
    energy = (R ** 2).sum(1)  # (B, T)
    quiet = (energy <= torch.quantile(energy, 0.6, dim=1, keepdim=True)).unsqueeze(1)
    return (((E ** 0.3 - R ** 0.3) ** 2) * quiet).sum() / (quiet.sum() * E.shape[1] + 1e-8)


class MetricDiscriminator(torch.nn.Module):
    """MetricGAN 판별자 (MP-SENet 구조). (추정, clean) 압축 크기 스펙트럼 -> 정규화 PESQ 예측 [0, 1]."""

    def __init__(self, ch=16):
        super().__init__()
        layers, c_in = [], 2
        for c_out in (ch, ch * 2, ch * 4, ch * 8):
            layers += [torch.nn.utils.spectral_norm(torch.nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False)),
                       torch.nn.InstanceNorm2d(c_out, affine=True), torch.nn.PReLU(c_out)]
            c_in = c_out
        self.conv = torch.nn.Sequential(*layers, torch.nn.AdaptiveMaxPool2d(1), torch.nn.Flatten())
        self.head = torch.nn.Sequential(
            torch.nn.utils.spectral_norm(torch.nn.Linear(ch * 8, ch * 4)), torch.nn.Dropout(0.3),
            torch.nn.PReLU(ch * 4), torch.nn.utils.spectral_norm(torch.nn.Linear(ch * 4, 1)))
        self.beta = torch.nn.Parameter(torch.ones(1))  # 학습 가능한 시그모이드 기울기
        self.register_buffer("win", torch.hann_window(400), persistent=False)

    def spec(self, x):
        return torch.stft(x, 400, 100, window=self.win, return_complex=True).abs().clamp(1e-8) ** 0.3

    def forward(self, est, ref):
        z = torch.stack([self.spec(est), self.spec(ref)], 1)
        return 1.2 * torch.sigmoid(self.beta * self.head(self.conv(z))).squeeze(-1)


def _pesq_norm(pair):
    """정규화 PESQ ((PESQ-1)/3.5). 계산 실패(무음 등)면 nan."""
    from pesq import pesq
    ref, est = pair
    try:
        return (pesq(FS, ref.astype("float64"), est.astype("float64"), "wb") - 1) / 3.5
    except Exception:
        return float("nan")


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speech_dirs", nargs="+", required=True)
    p.add_argument("--noise_dirs", nargs="+", required=True)
    p.add_argument("--known_noise_dirs", nargs="+", default=[], help="과제 잡음 원본(NOISEX-92, Nonspeech)")
    p.add_argument("--known_ratio", type=float, default=0.5, help="잡음을 known에서 뽑을 확률")
    p.add_argument("--speech2_dirs", nargs="+", default=[], help="두 번째 음성 풀 (예: 과제 train clean)")
    p.add_argument("--speech2_ratio", type=float, default=0.0, help="음성을 speech2에서 뽑을 확률")
    p.add_argument("--babble_ratio", type=float, default=0.0, help="speech_dirs 음성을 겹친 babble을 잡음으로 쓸 확률")
    p.add_argument("--val_dir", nargs="+", default=[f"{HERE}/data/challenge/train"],
                   help="여러 개면 세트별 평균 PESQ의 평균으로 best를 고른다")
    p.add_argument("--test_dir", nargs="+", default=[f"{HERE}/data/challenge/validation"])
    p.add_argument("--init", default=f"{HERE}/ckpt/Predictor.pt")
    p.add_argument("--out", default=f"{HERE}/runs/base")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--samples_per_epoch", type=int, default=8000)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=4, help="OOM이면 줄이고 --accum을 늘린다")
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--snr", type=float, nargs=2, default=(-5.0, 20.0))
    p.add_argument("--quiet_weight", type=float, default=0.0)
    p.add_argument("--metric_weight", type=float, default=0.0,
                   help="MetricGAN 생성기 손실 가중치. 0이면 판별자를 쓰지 않는다(기존 동작)")
    p.add_argument("--d_lr", type=float, default=5e-4)
    p.add_argument("--d_warmup", type=int, default=500, help="처음 N 스텝은 판별자만 학습(Predictor 고정)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit_eval", type=int, default=0, help="동작 확인용: 검증/테스트 파일 수 제한")
    p.add_argument("--shape_target", action="store_true", help="학습 목표를 성형 clean(shaping.shape)으로")
    p.add_argument("--baseline_post", action="store_true",
                   help="epoch 0 기준점을 원본 출력 + 성형 후처리 점수로 (후처리보다 나아야 best 갱신)")
    p.add_argument("--eval_batch", type=int, default=16, help="검증 배치. 두 학습을 동시에 돌릴 때 줄인다")
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    speech, noise = list_audio(a.speech_dirs), list_audio(a.noise_dirs)
    known = list_audio(a.known_noise_dirs) if a.known_noise_dirs else []
    speech2 = list_audio(a.speech2_dirs) if a.speech2_dirs else []
    print(f"학습 음성 {len(speech)}개 + 음성2 {len(speech2)}개 (비율 {a.speech2_ratio if speech2 else 0}), "
          f"일반 잡음 {len(noise)}개, 원본 잡음 {len(known)}개 (원본 비율 {a.known_ratio if known else 0}), "
          f"babble 비율 {a.babble_ratio}")
    loader = DataLoader(
        Mixer(speech, noise, a.samples_per_epoch, int(a.seconds * FS), *a.snr, known, a.known_ratio,
              speech2, a.speech2_ratio, a.babble_ratio, a.shape_target),
        batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
        pin_memory=True, worker_init_fn=seed_worker, persistent_workers=a.workers > 0)
    vals = {os.path.basename(d.rstrip("/")): read_set(d)[:a.limit_eval or None] for d in a.val_dir}
    tests = {os.path.basename(d.rstrip("/")): read_set(d)[:a.limit_eval or None] for d in a.test_dir}
    print("검증", {k: len(v) for k, v in vals.items()}, "테스트", {k: len(v) for k, v in tests.items()})

    def run_val(post=False):
        """세트별 평균의 평균 PESQ, 평균 SNR, 세트별 PESQ. post=True면 출력에 성형 후처리."""
        per = {k: evaluate(model, v, device, pool, a.eval_batch, post) for k, v in vals.items()}
        pesq_by = {k: float(r[:, 0].mean()) for k, r in per.items()}
        return (float(np.mean(list(pesq_by.values()))),
                float(np.mean([r[:, 1].mean() for r in per.values()])), pesq_by)

    model, cfg = load_model(a.init, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.8, 0.99), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-6)
    loss_fn = HybridLoss().to(device)
    disc = d_opt = None
    if a.metric_weight:
        disc = MetricDiscriminator().to(device)
        d_opt = torch.optim.AdamW(disc.parameters(), lr=a.d_lr, betas=(0.8, 0.99))
    gstep = 0  # 전체 미니배치 수 (판별자 워밍업 판단)
    last, best_path = f"{a.out}/last.pt", f"{a.out}/best.pt"

    def save(path, epoch, extra=None):
        torch.save({"cfg": cfg, "model": model.state_dict(), "epoch": epoch, **(extra or {})}, path)

    def log(entry):
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        with open(f"{a.out}/log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    pool = ProcessPoolExecutor(max(1, a.workers))
    start, bad = 1, 0
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        if disc is not None and "disc" in ck:
            disc.load_state_dict(ck["disc"])
            d_opt.load_state_dict(ck["d_opt"])
            gstep = ck.get("gstep", 0)
    else:
        # epoch 0 = 학습 전 가중치. 학습해도 이보다 못하면 best.pt는 원본 그대로 남는다.
        best, vsnr, by = run_val()
        save(best_path, 0)
        log({"epoch": 0, "val_pesq": best, "val_snr": vsnr, "val_by": by})
        if a.baseline_post:
            best, vsnr, by = run_val(post=True)
            log({"epoch": 0, "post": "shape", "val_pesq": best, "val_snr": vsnr, "val_by": by})

    for epoch in range(start, a.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        opt.zero_grad()
        d_total, g_total, d_count = 0.0, 0.0, 0
        for step, (noisy, clean) in enumerate(loader, 1):
            noisy, clean = noisy.to(device), clean.to(device)
            gstep += 1
            warm = disc is not None and gstep <= a.d_warmup
            if warm:  # 판별자 워밍업: Predictor는 고정, 출력만 만든다
                with torch.no_grad():
                    est = model(noisy, sr=FS)
                loss = torch.zeros((), device=device)
            else:
                est = model(noisy, sr=FS)
                loss = loss_fn(est, clean, FS)
                if a.quiet_weight:
                    loss = loss + a.quiet_weight * quiet_loss(est, clean)
                if disc is not None:
                    disc.requires_grad_(False)
                    g_loss = F.mse_loss(disc(est, clean), torch.ones(est.shape[0], device=device))
                    disc.requires_grad_(True)
                    loss = loss + a.metric_weight * g_loss
                    g_total += g_loss.item()
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                (loss / a.accum).backward()
                total, count = total + loss.item(), count + 1
                if step % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    opt.zero_grad()
            if disc is not None:
                # 판별자: clean-clean -> 1, 추정·noisy -> 실제 정규화 PESQ
                e_np, n_np, c_np = (t.detach().float().cpu().numpy() for t in (est, noisy, clean))
                q = np.array(list(pool.map(_pesq_norm, [(c, x) for c, x in zip(c_np, e_np)] +
                                           [(c, x) for c, x in zip(c_np, n_np)])), dtype="float32")
                if np.isfinite(q).all():
                    q = torch.from_numpy(q).to(device)
                    B = est.shape[0]
                    one = torch.ones(B, device=device)
                    d_loss = (F.mse_loss(disc(clean, clean), one) + F.mse_loss(disc(est.detach(), clean), q[:B])
                              + F.mse_loss(disc(noisy, clean), q[B:]))
                    d_opt.zero_grad()
                    d_loss.backward()
                    d_opt.step()
                    d_total, d_count = d_total + d_loss.item(), d_count + 1
            if step == 1 or step % 100 == 0:
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
                extra = (f" d_loss {d_total / max(1, d_count):.4f} g_metric {g_total / max(1, count):.4f}"
                         f"{' (warmup)' if warm else ''}") if disc is not None else ""
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {loss.item():.3f}{extra} "
                      f"VRAM {mem:.1f}GB {(time.time() - t0) / step:.2f}s/step", flush=True)

        score, vsnr, by = run_val()
        sched.step(score)
        if score > best + 0.001:
            best, bad = score, 0
            save(best_path, epoch)
        else:
            bad += 1
        extra = {"disc": disc.state_dict(), "d_opt": d_opt.state_dict(), "gstep": gstep} if disc is not None else {}
        save(last, epoch, {"opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "bad": bad, **extra})
        log({"epoch": epoch, "train_loss": total / max(1, count), "val_pesq": score,
             **({"d_loss": d_total / max(1, d_count), "g_metric": g_total / max(1, count)} if disc is not None else {}),
             "val_snr": vsnr, "val_by": by, "best": best, "lr": opt.param_groups[0]["lr"],
             "minutes": (time.time() - t0) / 60})
        if bad >= a.patience:
            print("조기 종료")
            break

    # 테스트: 학습 전(원본)과 검증 최고 가중치를 같은 파일에서 비교 (세트별)
    models = {name: load_model(path, device)[0] for name, path in (("original", a.init), ("best", best_path))}
    summary = {}
    for tname, test in tests.items():
        # baseline_post면 original은 성형 후처리를 붙여 채점. best가 epoch 0(원본)이면 그대로 후처리가 이긴 것.
        res = {name: evaluate(m, test, device, pool, a.eval_batch, a.baseline_post and name == "original")
               for name, m in models.items()}
        d = res["best"][:, 0] - res["original"][:, 0]
        summary[tname] = {
            "test_original_pesq": float(res["original"][:, 0].mean()),
            "test_original_snr": float(res["original"][:, 1].mean()),
            "test_best_pesq": float(res["best"][:, 0].mean()),
            "test_best_snr": float(res["best"][:, 1].mean()),
            "diff_pesq": float(d.mean()),
            "diff_ci95": float(1.96 * d.std(ddof=1) / math.sqrt(len(d))),
            "files_better": int((d > 0).sum()), "files": len(d),
        }
        with open(f"{a.out}/test_per_file_{tname}.csv", "w", encoding="utf-8") as f:
            f.write("segment_id,noise_category,snr_db,pesq_original,pesq_best,snr_original,snr_best\n")
            for it, o, b in zip(test, res["original"], res["best"]):
                m = it[2]
                f.write(f"{m['segment_id']},{m['noise_category']},{m['target_snr_db']},"
                        f"{o[0]:.4f},{b[0]:.4f},{o[1]:.2f},{b[1]:.2f}\n")
    print(json.dumps(summary, indent=2))
    with open(f"{a.out}/test_summary.json", "w", encoding="utf-8") as f:
        json.dump({**summary, "args": vars(a)}, f, ensure_ascii=False, indent=2)
    pool.shutdown()


if __name__ == "__main__":
    main()
