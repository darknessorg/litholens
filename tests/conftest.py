import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WEIGHTS = ROOT / "weights" / "lithonet_v1.pth"


@pytest.fixture(scope="session")
def clean_image():
    from lithonet.data import generate_clean
    return generate_clean(128, np.random.default_rng(11))


@pytest.fixture(scope="session")
def weights_path():
    if not WEIGHTS.exists():
        pytest.skip("model weights not present (run: python -m lithonet.train)")
    return WEIGHTS
