"""Physics-inspired degradation pipeline for inspection imagery.

Models the dominant corruption sources of high-throughput acquisition:

* optics / focus      -> Gaussian, anisotropic and motion blur
* reduced pixel count -> down-sampling followed by naive re-upsampling
* low electron dose   -> Poisson (shot) noise
* sensor / readout    -> additive Gaussian noise, salt-and-pepper hits
* raster scanning     -> per-row gain and offset banding
* transport / storage -> JPEG compression artifacts

``degrade`` samples a random corruption recipe (optionally scaled by a
severity tier) and returns both the degraded frame and the exact parameters
used, so every training pair and benchmark case is reproducible.
"""

from __future__ import annotations

import numpy as np
import cv2

SEVERITY_TIERS = ("mild", "medium", "severe")

_TIERS = {
    # ranges: blur sigma, downscale choices, photon budget, gaussian sigma,
    # scan-line probability, jpeg probability
    "mild": dict(blur=(0.4, 0.9), down=(1, 1, 2), photons=(120.0, 250.0),
                 gauss=(0.01, 0.03), p_scan=0.15, p_jpeg=0.10),
    "medium": dict(blur=(0.8, 1.6), down=(2, 2, 3), photons=(40.0, 120.0),
                   gauss=(0.03, 0.07), p_scan=0.30, p_jpeg=0.20),
    "severe": dict(blur=(1.4, 2.4), down=(2, 3, 4), photons=(15.0, 45.0),
                   gauss=(0.07, 0.13), p_scan=0.55, p_jpeg=0.30),
    # blind: full training range
    "blind": dict(blur=(0.3, 2.4), down=(1, 2, 2, 3, 4), photons=(15.0, 250.0),
                  gauss=(0.01, 0.13), p_scan=0.30, p_jpeg=0.20),
}


def _motion_kernel(length, angle_deg):
    k = np.zeros((length, length), np.float32)
    c = length // 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.cos(t), np.sin(t)
    for i in range(length):
        u = i - c
        x, y = int(round(c + u * dx)), int(round(c + u * dy))
        if 0 <= x < length and 0 <= y < length:
            k[y, x] = 1.0
    s = k.sum()
    return k / s if s > 0 else k


def sample_params(rng, severity="blind"):
    """Sample a corruption recipe for a severity tier."""
    t = _TIERS[severity]
    p = {
        "blur_sigma": float(rng.uniform(*t["blur"])) if rng.random() < 0.8 else 0.0,
        "motion_len": 0,
        "motion_angle": 0.0,
        "down": int(rng.choice(t["down"])),
        "photons": float(rng.uniform(*t["photons"])) if rng.random() < 0.85 else 0.0,
        "gauss_sigma": float(rng.uniform(*t["gauss"])),
        "scan_amp": float(rng.uniform(0.01, 0.05)) if rng.random() < t["p_scan"] else 0.0,
        "sp_density": float(rng.uniform(0.0005, 0.004)) if rng.random() < 0.08 else 0.0,
        "jpeg_q": int(rng.integers(30, 85)) if rng.random() < t["p_jpeg"] else 0,
    }
    if p["blur_sigma"] > 0 and rng.random() < 0.15:
        p["motion_len"] = int(rng.choice([5, 7, 9]))
        p["motion_angle"] = float(rng.uniform(0.0, 180.0))
    return p


def apply_params(clean, p, rng):
    """Apply an explicit corruption recipe to a clean frame."""
    img = clean.astype(np.float32).copy()
    h, w = img.shape

    # --- blur -----------------------------------------------------------
    if p.get("blur_sigma", 0) > 0:
        img = cv2.GaussianBlur(img, (0, 0), float(p["blur_sigma"]))
    if p.get("motion_len", 0) >= 3:
        img = cv2.filter2D(img, -1, _motion_kernel(int(p["motion_len"]), p.get("motion_angle", 0.0)))

    # --- resolution loss ------------------------------------------------
    s = int(p.get("down", 1))
    if s > 1:
        small = cv2.resize(img, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    # --- shot noise (photon-limited acquisition) ------------------------
    a = float(p.get("photons", 0))
    if a > 0:
        img = rng.poisson(np.clip(img, 0.0, 1.0) * a).astype(np.float32) / a

    # --- scan-line banding ----------------------------------------------
    if p.get("scan_amp", 0) > 0:
        amp = float(p["scan_amp"])
        gain = 1.0 + cv2.GaussianBlur(rng.standard_normal((h, 1)).astype(np.float32),
                                      (0, 0), 1.0) * amp
        off = cv2.GaussianBlur(rng.standard_normal((h, 1)).astype(np.float32),
                               (0, 0), 1.0) * amp
        img = img * gain + off

    # --- readout noise --------------------------------------------------
    g = float(p.get("gauss_sigma", 0))
    if g > 0:
        img = img + rng.standard_normal(img.shape).astype(np.float32) * g

    # --- salt & pepper --------------------------------------------------
    d = float(p.get("sp_density", 0))
    if d > 0:
        mask = rng.random(img.shape)
        img[mask < d / 2] = 0.0
        img[mask > 1.0 - d / 2] = 1.0

    img = np.clip(img, 0.0, 1.0)

    # --- compression ----------------------------------------------------
    q = int(p.get("jpeg_q", 0))
    if q > 0:
        u8 = (img * 255.0 + 0.5).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def degrade(clean, rng=None, severity="blind"):
    """Degrade a clean frame with a randomly sampled recipe.

    Returns ``(degraded, params)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    if severity not in _TIERS:
        raise ValueError(f"unknown severity: {severity!r} (choose from {tuple(_TIERS)})")
    p = sample_params(rng, severity)
    return apply_params(clean, p, rng), p
