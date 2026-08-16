"""LithoNet: a compact residual channel-attention U-Net for blind restoration.

Design goals, in order:

1. *Faithfulness* — the network predicts a residual correction on top of the
   input, so featureless regions pass through untouched and printed defects
   are preserved rather than hallucinated away.
2. *Speed on modest hardware* — the frame is pixel-unshuffled to half
   resolution before any convolution, which cuts full-resolution compute by
   4x while keeping sub-pixel detail available to the final shuffle layer.
3. *Small footprint* — ~1.4 M parameters (~6 MB fp32), fast enough for
   CPU-only inference and trivially exportable.

Input/output: (N, 1, H, W) float tensors in [0, 1]. Arbitrary H, W are
handled by internal reflect padding to a multiple of 8.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style gating over channels."""

    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(4, ch // reduction)
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.body(x)


class RCAB(nn.Module):
    """Residual channel-attention block."""

    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            ChannelAttention(ch),
        )

    def forward(self, x):
        return x + self.body(x)


def _stack(ch, n):
    return nn.Sequential(*[RCAB(ch) for _ in range(n)])


class LithoNet(nn.Module):
    def __init__(self, base=32, mid_blocks=3):
        super().__init__()
        self.base = base
        self.mid_blocks = mid_blocks
        b2, b4 = base * 2, base * 4

        self.unshuffle = nn.PixelUnshuffle(2)
        self.head = nn.Conv2d(4, base, 3, padding=1)

        self.enc1 = _stack(base, 2)
        self.down1 = nn.Conv2d(base, b2, 3, stride=2, padding=1)
        self.enc2 = _stack(b2, 2)
        self.down2 = nn.Conv2d(b2, b4, 3, stride=2, padding=1)

        self.mid = _stack(b4, mid_blocks)

        self.up2 = nn.Conv2d(b4, b2, 3, padding=1)
        self.fuse2 = nn.Conv2d(b2 * 2, b2, 3, padding=1)
        self.dec2 = _stack(b2, 2)
        self.up1 = nn.Conv2d(b2, base, 3, padding=1)
        self.fuse1 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.dec1 = _stack(base, 2)

        self.tail = nn.Conv2d(base, 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        n, c, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x

        f0 = self.head(self.unshuffle(xp))
        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))

        d2 = F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False)
        d2 = self.dec2(self.fuse2(torch.cat([self.up2(d2), e2], dim=1)))
        d1 = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(d1), e1], dim=1)))

        delta = self.shuffle(self.tail(d1))
        y = xp + delta
        if pad_h or pad_w:
            y = y[..., :h, :w]
        return y

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def save_checkpoint(path, model, **meta):
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"base": model.base, "mid_blocks": model.mid_blocks},
        **meta,
    }, path)


def load_model(path, device="cpu"):
    """Load a LithoNet checkpoint. Returns (model, metadata)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {"base": 32, "mid_blocks": 3})
    model = LithoNet(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
