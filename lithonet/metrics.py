"""Image-quality metrics: full-reference (PSNR, SSIM) and no-reference."""

from __future__ import annotations

import numpy as np
import cv2
from skimage.metrics import structural_similarity
from skimage.restoration import estimate_sigma

PSNR_CAP = 99.0


def psnr(reference, image, data_range=1.0):
    """Peak signal-to-noise ratio in dB (capped at 99 for identical images)."""
    a = reference.astype(np.float64)
    b = image.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return PSNR_CAP
    return min(PSNR_CAP, 10.0 * np.log10((data_range ** 2) / mse))


def ssim(reference, image, data_range=1.0):
    """Structural similarity index in [-1, 1]."""
    return float(structural_similarity(reference.astype(np.float64),
                                       image.astype(np.float64),
                                       data_range=data_range))


def noise_sigma(image):
    """Wavelet-based estimate of additive noise sigma (in [0,1] units)."""
    return float(estimate_sigma(image.astype(np.float64)))


def sharpness(image):
    """Variance of the Laplacian — a standard focus/sharpness proxy."""
    return float(cv2.Laplacian(image.astype(np.float32), cv2.CV_32F).var())


def full_reference(reference, image):
    return {"psnr": psnr(reference, image), "ssim": ssim(reference, image)}


def no_reference(image):
    return {"noise_sigma": noise_sigma(image), "sharpness": sharpness(image)}
