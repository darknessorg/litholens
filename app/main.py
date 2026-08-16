"""LithoLens API server.

Serves the web console and a small REST API:

    GET  /api/health            service + model status
    GET  /api/samples           bundled demo frames (manifest)
    GET  /api/samples/{id}      one demo frame as PNG
    POST /api/simulate          apply a controlled degradation recipe
    POST /api/restore           restore a frame (LithoNet or classical baseline)

Interactive API docs are available at /api/docs.
"""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lithonet import __version__
from lithonet.baselines import BASELINES
from lithonet.degrade import apply_params
from lithonet.metrics import full_reference, no_reference

from .inference import Restorer

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "lithonet_v1.pth"
SAMPLES_DIR = ROOT / "samples"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MAX_SIDE = 2048

state: dict = {"restorer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if WEIGHTS.exists():
        state["restorer"] = Restorer(WEIGHTS)
    yield
    state["restorer"] = None


app = FastAPI(title="LithoLens", version=__version__, lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _decode_upload(data: bytes) -> tuple[np.ndarray, bool]:
    """Decode arbitrary uploaded image bytes to float32 [0,1] grayscale.

    Returns (image, was_resized). Frames larger than MAX_SIDE on either side
    are downscaled to keep latency predictable.
    """
    buf = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(415, "could not decode image (use PNG, JPEG, BMP or TIFF)")
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32) / 255.0

    resized = False
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        resized = True
    return np.clip(img, 0.0, 1.0).astype(np.float32), resized


def _to_data_url(img: np.ndarray) -> str:
    u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise HTTPException(500, "failed to encode result")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_bool(v: str | bool | None) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# --------------------------------------------------------------------------- #
# endpoints
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health():
    r = state["restorer"]
    info = {
        "status": "ok",
        "version": __version__,
        "model_loaded": r is not None,
    }
    if r is not None:
        info.update({
            "device": r.device,
            "params_m": round(r.model.num_params / 1e6, 2),
            "val_psnr": round(float(r.meta.get("val_psnr", 0.0)), 2),
            "trained_iters": int(r.meta.get("iters", 0)),
        })
    return info


@app.get("/api/samples")
def list_samples():
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        return []
    return json.loads(manifest.read_text())


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str):
    if not sample_id.replace("_", "").isalnum():
        raise HTTPException(404, "unknown sample")
    path = SAMPLES_DIR / f"{sample_id}.png"
    if not path.exists():
        raise HTTPException(404, "unknown sample")
    return FileResponse(path, media_type="image/png")


@app.post("/api/simulate")
async def simulate(
    file: UploadFile = File(...),
    blur_sigma: float = Form(0.0),
    down: int = Form(1),
    photons: float = Form(0.0),
    gauss_sigma: float = Form(0.0),
    scan_amp: float = Form(0.0),
    jpeg_q: int = Form(0),
    seed: int = Form(0),
):
    """Apply a controlled, reproducible degradation recipe to a clean frame."""
    img, _ = _decode_upload(await file.read())
    params = {
        "blur_sigma": float(np.clip(blur_sigma, 0.0, 4.0)),
        "motion_len": 0,
        "down": int(down) if int(down) in (1, 2, 3, 4) else 1,
        "photons": float(np.clip(photons, 0.0, 1000.0)),
        "gauss_sigma": float(np.clip(gauss_sigma, 0.0, 0.25)),
        "scan_amp": float(np.clip(scan_amp, 0.0, 0.1)),
        "sp_density": 0.0,
        "jpeg_q": int(np.clip(jpeg_q, 0, 95)),
    }
    rng = np.random.default_rng(int(seed) or None)
    degraded = apply_params(img, params, rng)
    return {
        "image": _to_data_url(degraded),
        "params": params,
        "metrics": {"vs_clean": full_reference(img, degraded)},
        "width": int(degraded.shape[1]),
        "height": int(degraded.shape[0]),
    }


@app.post("/api/restore")
async def restore(
    file: UploadFile = File(...),
    reference: Optional[UploadFile] = File(None),
    method: str = Form("lithonet"),
    scale: int = Form(1),
    ensemble: str = Form("false"),
):
    """Restore a degraded frame.

    ``method``: ``lithonet`` (neural), ``nlm`` or ``bilateral`` (classical).
    ``reference``: optional pristine frame for ground-truth PSNR/SSIM.
    """
    img, resized = _decode_upload(await file.read())
    use_ensemble = _parse_bool(ensemble)

    if method == "lithonet":
        r = state["restorer"]
        if r is None:
            raise HTTPException(503, "model weights not loaded — train or download lithonet_v1.pth")
        out, info = r.restore(img, scale=int(scale), ensemble=use_ensemble)
    elif method in BASELINES:
        import time
        t0 = time.time()
        work = img
        if int(scale) > 1:
            work = cv2.resize(img, (img.shape[1] * int(scale), img.shape[0] * int(scale)),
                              interpolation=cv2.INTER_CUBIC)
        out = BASELINES[method](work)
        info = {"elapsed_ms": round((time.time() - t0) * 1000.0, 1), "tiles": 1,
                "scale": int(scale), "ensemble": False, "device": "cpu",
                "height": out.shape[0], "width": out.shape[1]}
    else:
        raise HTTPException(422, f"unknown method {method!r}")

    metrics = {"input": no_reference(img), "output": no_reference(out)}

    base = img
    if base.shape != out.shape:
        base = cv2.resize(img, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
    correction_rms = float(np.sqrt(np.mean((out - base) ** 2)))

    if reference is not None:
        ref, _ = _decode_upload(await reference.read())
        if ref.shape != out.shape:
            ref = cv2.resize(ref, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        ref_in = ref
        if ref.shape != img.shape:
            ref_in = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        metrics["input"].update(full_reference(ref_in, img))
        metrics["output"].update(full_reference(ref, out))

    return {
        "restored": _to_data_url(out),
        "method": method,
        "metrics": metrics,
        "correction_rms": round(correction_rms, 5),
        "timing": info,
        "input_resized": resized,
    }


# static console (mounted last so /api keeps priority)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="console")
