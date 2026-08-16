"""Classical restoration baselines used for honest benchmarking."""

from __future__ import annotations

import numpy as np
import cv2

from .metrics import noise_sigma


def restore_nlm(image):
    """Non-local means denoising with automatic strength selection."""
    u8 = (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h = max(3.0, 1.2 * noise_sigma(image) * 255.0)
    out = cv2.fastNlMeansDenoising(u8, None, h=float(h),
                                   templateWindowSize=7, searchWindowSize=21)
    return out.astype(np.float32) / 255.0


def restore_bilateral(image):
    """Edge-preserving bilateral filter followed by unsharp masking."""
    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    smooth = cv2.bilateralFilter(img, d=7, sigmaColor=0.12, sigmaSpace=5.0)
    blur = cv2.GaussianBlur(smooth, (0, 0), 1.0)
    out = smooth + 0.6 * (smooth - blur)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


BASELINES = {
    "nlm": restore_nlm,
    "bilateral": restore_bilateral,
}
