"""Train LithoNet on synthetically degraded wafer-pattern imagery.

The trainer is fully self-contained: it generates its own clean data pool,
degrades patches on the fly with fresh random corruption recipes, and keeps
the best checkpoint (by validation PSNR) plus an exponential moving average
of the weights, which is usually a little sharper than the raw weights.

Examples
--------
    python -m lithonet.train --iters 4000 --out weights/lithonet_v1.pth
    python -m lithonet.train --minutes 30            # stop on a time budget
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import generate_clean, generate_pool
from .degrade import degrade
from .metrics import psnr
from .model import LithoNet, save_checkpoint


def charbonnier(pred, target, eps=1e-3):
    return torch.sqrt((pred - target) ** 2 + eps * eps).mean()


_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
_SOBEL_Y = _SOBEL_X.transpose(2, 3)


def gradient_loss(pred, target):
    gx_p = F.conv2d(pred, _SOBEL_X, padding=1)
    gy_p = F.conv2d(pred, _SOBEL_Y, padding=1)
    gx_t = F.conv2d(target, _SOBEL_X, padding=1)
    gy_t = F.conv2d(target, _SOBEL_Y, padding=1)
    return (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()


def build_val_set(n_per_tier=8, size=128, seed=123):
    """Fixed, reproducible validation pairs across all severity tiers."""
    rng = np.random.default_rng(seed)
    pairs = []
    for tier in ("mild", "medium", "severe"):
        for _ in range(n_per_tier):
            clean = generate_clean(size, rng)
            noisy, _ = degrade(clean, rng, severity=tier)
            pairs.append((noisy, clean))
    return pairs


@torch.no_grad()
def validate(model, pairs, device):
    model.eval()
    scores = []
    for noisy, clean in pairs:
        x = torch.from_numpy(noisy).view(1, 1, *noisy.shape).to(device)
        y = model(x).clamp(0.0, 1.0).squeeze().cpu().numpy()
        scores.append(psnr(clean, y))
    model.train()
    return float(np.mean(scores))


def sample_batch(pool, rng, batch, patch):
    """Random crops + dihedral augmentation + fresh degradations."""
    xs, ys = [], []
    n, size, _ = pool.shape
    for _ in range(batch):
        img = pool[rng.integers(0, n)]
        top = int(rng.integers(0, size - patch + 1))
        left = int(rng.integers(0, size - patch + 1))
        clean = img[top:top + patch, left:left + patch]
        k = int(rng.integers(0, 4))
        clean = np.rot90(clean, k)
        if rng.random() < 0.5:
            clean = clean[:, ::-1]
        clean = np.ascontiguousarray(clean)
        noisy, _ = degrade(clean, rng, severity="blind")
        xs.append(noisy)
        ys.append(clean)
    x = torch.from_numpy(np.stack(xs)).unsqueeze(1)
    y = torch.from_numpy(np.stack(ys)).unsqueeze(1)
    return x, y


def train(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)
    rng = np.random.default_rng(args.seed)

    print(f"[data ] generating clean pool: {args.pool} x {args.pool_size}px ...", flush=True)
    t0 = time.time()
    pool = generate_pool(args.pool, args.pool_size, seed=args.seed)
    print(f"[data ] pool ready in {time.time() - t0:.1f}s", flush=True)

    val_pairs = build_val_set()
    input_psnr = float(np.mean([psnr(c, x) for x, c in val_pairs]))
    print(f"[val  ] degraded-input PSNR: {input_psnr:.2f} dB over {len(val_pairs)} frames", flush=True)

    model = LithoNet(base=args.base, mid_blocks=args.mid).to(device)
    model.train()
    print(f"[model] LithoNet base={args.base} mid={args.mid} params={model.num_params/1e6:.2f}M on {device}", flush=True)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * 0.05)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best = -1.0
    deadline = time.time() + args.minutes * 60 if args.minutes > 0 else None
    t_start = time.time()

    for it in range(1, args.iters + 1):
        x, y = sample_batch(pool, rng, args.batch, args.patch)
        x, y = x.to(device), y.to(device)

        pred = model(x)
        loss = charbonnier(pred, y) + 0.1 * gradient_loss(pred, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            d = 0.999
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm, alpha=1.0 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        if it % 50 == 0:
            speed = it / (time.time() - t_start)
            print(f"[train] it {it:5d}/{args.iters}  loss {loss.item():.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {speed:.2f} it/s", flush=True)

        if it % args.val_every == 0 or it == args.iters:
            v_raw = validate(model, val_pairs, device)
            v_ema = validate(ema, val_pairs, device)
            pick, v = (ema, v_ema) if v_ema >= v_raw else (model, v_raw)
            tag = "ema" if pick is ema else "raw"
            print(f"[val  ] it {it:5d}  raw {v_raw:.2f} dB  ema {v_ema:.2f} dB  "
                  f"(input {input_psnr:.2f} dB)", flush=True)
            if v > best:
                best = v
                save_checkpoint(args.out, pick, iters=it, val_psnr=best,
                                input_psnr=input_psnr, variant=tag)
                print(f"[ckpt ] saved {args.out}  ({tag}, {best:.2f} dB, +{best - input_psnr:.2f} dB)", flush=True)

        if deadline and time.time() > deadline:
            print(f"[train] time budget reached at iteration {it}", flush=True)
            break

    print(f"[done ] best val PSNR {best:.2f} dB  (+{best - input_psnr:.2f} dB over degraded input)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Train LithoNet on synthetic wafer imagery")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--minutes", type=float, default=0, help="optional wall-clock budget (0 = none)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--mid", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pool", type=int, default=700, help="number of clean frames in the training pool")
    ap.add_argument("--pool-size", type=int, default=160, help="side length of pooled frames")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="weights/lithonet_v1.pth")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
