import numpy as np
import pytest

from lithonet.degrade import apply_params, degrade
from lithonet.metrics import psnr


def _mean_psnr(clean, severity, n=5):
    vals = []
    for s in range(n):
        noisy, _ = degrade(clean, np.random.default_rng(s), severity=severity)
        vals.append(psnr(clean, noisy))
    return float(np.mean(vals))


def test_degrade_is_reproducible(clean_image):
    a, pa = degrade(clean_image, np.random.default_rng(7))
    b, pb = degrade(clean_image, np.random.default_rng(7))
    assert pa == pb
    assert np.array_equal(a, b)


def test_severity_tiers_are_ordered(clean_image):
    mild = _mean_psnr(clean_image, "mild")
    medium = _mean_psnr(clean_image, "medium")
    severe = _mean_psnr(clean_image, "severe")
    assert mild > medium > severe


def test_identity_recipe_is_lossless(clean_image):
    p = {"blur_sigma": 0, "motion_len": 0, "down": 1, "photons": 0,
         "gauss_sigma": 0, "scan_amp": 0, "sp_density": 0, "jpeg_q": 0}
    out = apply_params(clean_image, p, np.random.default_rng(0))
    assert np.allclose(out, clean_image)


def test_output_stays_in_unit_range(clean_image):
    for s in range(4):
        noisy, _ = degrade(clean_image, np.random.default_rng(s), severity="severe")
        assert 0.0 <= float(noisy.min()) and float(noisy.max()) <= 1.0
        assert noisy.dtype == np.float32


def test_unknown_severity_rejected(clean_image):
    with pytest.raises(ValueError):
        degrade(clean_image, np.random.default_rng(0), severity="apocalyptic")


def test_downsampling_removes_detail(clean_image):
    p = {"blur_sigma": 0, "motion_len": 0, "down": 4, "photons": 0,
         "gauss_sigma": 0, "scan_amp": 0, "sp_density": 0, "jpeg_q": 0}
    out = apply_params(clean_image, p, np.random.default_rng(0))
    assert psnr(clean_image, out) < 40.0
