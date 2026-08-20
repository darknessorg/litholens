"""End-to-end check of the run.py submission entry point."""

import numpy as np

import run


def test_batch_restore_contract(tmp_path, weights_path):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"  # deliberately not created: run.py must create it
    in_dir.mkdir()

    rng = np.random.default_rng(3)
    np.save(in_dir / "float_hw.npy", rng.random((64, 72), dtype=np.float32))
    np.save(in_dir / "uint8_hw1.npy", rng.integers(0, 256, (48, 48, 1), dtype=np.uint8))

    rc = run.main([str(in_dir), str(out_dir), "--weights", str(weights_path)])
    assert rc == 0

    for name, shape in (("float_hw.npy", (64, 72)), ("uint8_hw1.npy", (48, 48))):
        out = np.load(out_dir / name)
        assert out.shape == shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_missing_input_dir_fails(tmp_path):
    assert run.main([str(tmp_path / "nope"), str(tmp_path / "out")]) == 1


def test_to_gray01_rejects_bad_shape():
    import pytest
    with pytest.raises(ValueError):
        run.to_gray01(np.zeros((4, 4, 7)), "bad.npy")
