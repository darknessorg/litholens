import numpy as np
import pytest

from lithonet.data import generate_clean, generate_pool


def test_clean_frame_shape_and_range():
    img = generate_clean(96, np.random.default_rng(0))
    assert img.shape == (96, 96)
    assert img.dtype == np.float32
    assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0


@pytest.mark.parametrize("kind", ["grating", "contacts", "cells", "routing", "blank"])
def test_every_pattern_family_generates(kind):
    img = generate_clean(96, np.random.default_rng(3), kind=kind)
    assert img.shape == (96, 96)
    assert np.isfinite(img).all()


def test_patterned_frames_have_structure():
    img = generate_clean(128, np.random.default_rng(5), kind="grating")
    assert float(img.std()) > 0.05  # not a flat frame


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        generate_clean(64, np.random.default_rng(0), kind="hexagons")


def test_pool_is_reproducible():
    a = generate_pool(4, 64, seed=42)
    b = generate_pool(4, 64, seed=42)
    assert a.shape == (4, 64, 64)
    assert np.array_equal(a, b)


def test_pool_varies_across_seeds():
    a = generate_pool(2, 64, seed=1)
    b = generate_pool(2, 64, seed=2)
    assert not np.array_equal(a, b)
