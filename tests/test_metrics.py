import numpy as np
import pytest

from lithonet.metrics import full_reference, no_reference, noise_sigma, psnr, sharpness, ssim


@pytest.fixture
def frame():
    x = np.linspace(0, 1, 96, dtype=np.float32)
    return (np.tile(x, (96, 1)) * 0.6 + 0.2).astype(np.float32)


def test_psnr_identical_is_capped(frame):
    assert psnr(frame, frame) == 99.0


def test_psnr_known_value(frame):
    noisy = np.clip(frame + 0.1, 0, 1.2)  # constant offset -> mse = 0.01
    assert psnr(frame, noisy) == pytest.approx(20.0, abs=0.01)


def test_psnr_decreases_with_noise(frame):
    rng = np.random.default_rng(1)
    small = frame + rng.standard_normal(frame.shape) * 0.02
    large = frame + rng.standard_normal(frame.shape) * 0.10
    assert psnr(frame, small) > psnr(frame, large)


def test_ssim_bounds(frame):
    rng = np.random.default_rng(2)
    noisy = np.clip(frame + rng.standard_normal(frame.shape) * 0.1, 0, 1)
    assert ssim(frame, frame) == pytest.approx(1.0)
    assert -1.0 <= ssim(frame, noisy) < 1.0


def test_noise_estimate_tracks_true_sigma(frame):
    rng = np.random.default_rng(3)
    lo = frame + rng.standard_normal(frame.shape) * 0.02
    hi = frame + rng.standard_normal(frame.shape) * 0.08
    assert noise_sigma(hi) > noise_sigma(lo)
    assert noise_sigma(hi) == pytest.approx(0.08, rel=0.4)


def test_sharpness_prefers_sharp_edges():
    img = np.zeros((64, 64), np.float32)
    img[:, 32:] = 1.0
    import cv2
    blurred = cv2.GaussianBlur(img, (0, 0), 2.0)
    assert sharpness(img) > sharpness(blurred)


def test_report_helpers(frame):
    fr = full_reference(frame, frame)
    nr = no_reference(frame)
    assert set(fr) == {"psnr", "ssim"}
    assert set(nr) == {"noise_sigma", "sharpness"}
