import numpy as np
import pytest

from lithonet.data import generate_clean
from lithonet.degrade import degrade
from lithonet.metrics import psnr


@pytest.fixture(scope="module")
def restorer(weights_path):
    from app.inference import Restorer
    return Restorer(weights_path)


def test_restoration_improves_psnr(restorer):
    """The core promise: restored frames beat degraded frames on PSNR."""
    rng = np.random.default_rng(99)
    gains = []
    for seed in range(3):
        clean = generate_clean(128, np.random.default_rng(seed + 50))
        noisy, _ = degrade(clean, rng, severity="medium")
        out, _ = restorer.restore(noisy)
        gains.append(psnr(clean, out) - psnr(clean, noisy))
    assert float(np.mean(gains)) > 1.0  # comfortably above break-even


def test_output_range_and_dtype(restorer):
    rng = np.random.default_rng(0)
    noisy, _ = degrade(generate_clean(96, rng), rng, severity="severe")
    out, info = restorer.restore(noisy)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    assert info["tiles"] == 1
    assert info["elapsed_ms"] > 0


def test_tiled_matches_whole_frame(restorer):
    """Feathered tiling must be visually identical to single-shot inference."""
    rng = np.random.default_rng(5)
    noisy, _ = degrade(generate_clean(448, rng), rng, severity="medium")
    whole, info_w = restorer.restore(noisy, tile=512)
    tiled, info_t = restorer.restore(noisy, tile=256, overlap=32)
    assert info_w["tiles"] == 1
    assert info_t["tiles"] > 1
    assert float(np.abs(whole - tiled).mean()) < 0.004


def test_upscale_doubles_dimensions(restorer):
    rng = np.random.default_rng(1)
    noisy, _ = degrade(generate_clean(96, rng), rng, severity="mild")
    out, info = restorer.restore(noisy, scale=2)
    assert out.shape == (192, 192)
    assert info["scale"] == 2


def test_ensemble_runs_and_stays_close(restorer):
    rng = np.random.default_rng(2)
    noisy, _ = degrade(generate_clean(96, rng), rng, severity="medium")
    plain, _ = restorer.restore(noisy)
    hq, info = restorer.restore(noisy, ensemble=True)
    assert info["ensemble"] is True
    assert float(np.abs(plain - hq).mean()) < 0.02  # refinement, not a different image


def test_invalid_inputs_rejected(restorer):
    with pytest.raises(ValueError):
        restorer.restore(np.zeros((8, 8, 3), np.float32))
    with pytest.raises(ValueError):
        restorer.restore(np.zeros((32, 32), np.float32), scale=3)
