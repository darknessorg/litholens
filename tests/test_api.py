import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lithonet.data import generate_clean
from lithonet.degrade import degrade


def _png_bytes(img):
    ok, buf = cv2.imencode(".png", (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client(weights_path):
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def pair():
    rng = np.random.default_rng(31)
    clean = generate_clean(128, rng)
    noisy, _ = degrade(clean, rng, severity="medium")
    return clean, noisy


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["params_m"] > 0


def test_console_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "LithoLens" in r.text


def test_samples_listed_and_served(client):
    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()
    assert len(samples) >= 4
    img = client.get(f"/api/samples/{samples[0]['id']}")
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/png"


def test_unknown_sample_404(client):
    assert client.get("/api/samples/nope").status_code == 404
    assert client.get("/api/samples/..%2Fsecret").status_code == 404


def test_simulate_endpoint(client, pair):
    clean, _ = pair
    r = client.post("/api/simulate",
                    files={"file": ("clean.png", _png_bytes(clean), "image/png")},
                    data={"gauss_sigma": "0.08", "down": "2", "seed": "3"})
    assert r.status_code == 200
    body = r.json()
    assert body["image"].startswith("data:image/png;base64,")
    assert body["metrics"]["vs_clean"]["psnr"] < 35.0  # visibly degraded
    assert body["params"]["down"] == 2


def test_restore_with_reference_improves_metrics(client, pair):
    clean, noisy = pair
    r = client.post(
        "/api/restore",
        files={"file": ("noisy.png", _png_bytes(noisy), "image/png"),
               "reference": ("clean.png", _png_bytes(clean), "image/png")},
        data={"method": "lithonet", "scale": "1", "ensemble": "false"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["restored"].startswith("data:image/png;base64,")
    m = body["metrics"]
    assert m["output"]["psnr"] > m["input"]["psnr"]
    assert m["output"]["ssim"] > m["input"]["ssim"]
    assert body["timing"]["elapsed_ms"] > 0


def test_restore_without_reference(client, pair):
    _, noisy = pair
    r = client.post("/api/restore",
                    files={"file": ("noisy.png", _png_bytes(noisy), "image/png")},
                    data={"method": "lithonet"})
    assert r.status_code == 200
    m = r.json()["metrics"]
    assert "psnr" not in m["output"]
    assert m["output"]["noise_sigma"] < m["input"]["noise_sigma"]


def test_classical_baseline(client, pair):
    _, noisy = pair
    r = client.post("/api/restore",
                    files={"file": ("noisy.png", _png_bytes(noisy), "image/png")},
                    data={"method": "nlm"})
    assert r.status_code == 200
    assert r.json()["method"] == "nlm"


def test_unknown_method_rejected(client, pair):
    _, noisy = pair
    r = client.post("/api/restore",
                    files={"file": ("noisy.png", _png_bytes(noisy), "image/png")},
                    data={"method": "magic"})
    assert r.status_code == 422


def test_garbage_upload_rejected(client):
    r = client.post("/api/restore",
                    files={"file": ("junk.png", b"not an image", "image/png")},
                    data={"method": "lithonet"})
    assert r.status_code == 415
