import numpy as np
import pytest
import torch

from lithonet.model import LithoNet, load_model, save_checkpoint


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = LithoNet(base=16, mid_blocks=1)
    m.eval()
    return m


@pytest.mark.parametrize("h,w", [(64, 64), (97, 113), (40, 200), (128, 96)])
def test_forward_preserves_shape(net, h, w):
    x = torch.rand(1, 1, h, w)
    with torch.no_grad():
        y = net(x)
    assert y.shape == x.shape


def test_batched_forward(net):
    x = torch.rand(3, 1, 64, 64)
    with torch.no_grad():
        y = net(x)
    assert y.shape == x.shape


def test_eval_is_deterministic(net):
    x = torch.rand(1, 1, 72, 72)
    with torch.no_grad():
        a, b = net(x), net(x)
    assert torch.equal(a, b)


def test_parameter_budget():
    m = LithoNet(base=32, mid_blocks=3)
    assert m.num_params < 2_500_000  # deployable on modest hardware


def test_checkpoint_roundtrip(tmp_path, net):
    path = tmp_path / "ckpt.pth"
    save_checkpoint(path, net, val_psnr=31.4, iters=100)
    loaded, meta = load_model(path)
    assert meta["val_psnr"] == pytest.approx(31.4)
    assert meta["config"] == {"base": 16, "mid_blocks": 1}
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(net(x), loaded(x))
