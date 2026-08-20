"""Submission entry point: batch-restore every .npy frame in a directory.

Usage:
    python run.py <input_dir> <output_dir> [--scale {1,2,4}] [--ensemble]

Reads every ``.npy`` file from the input directory, restores it with the
bundled LithoNet weights, and writes one ``.npy`` per input (same filename)
into the output directory, which is created if missing. Outputs are float32
grayscale arrays of shape (H, W), values in [0, 1], free of NaN/Inf.

Runs fully offline: weights ship in the repo, the device is picked
automatically (CUDA if available, else CPU), and no user interaction,
API keys or downloads are required.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DEFAULT_WEIGHTS = ROOT / "weights" / "lithonet_v1.pth"


def to_gray01(arr: np.ndarray, name: str) -> np.ndarray:
    """Coerce an arbitrary loaded array to float32 grayscale in [0, 1]."""
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = arr[:, :, :3].mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"{name}: unsupported shape {arr.shape}, expected (H, W), (H, W, 1) or (H, W, 3)")
    if arr.size == 0:
        raise ValueError(f"{name}: empty array")

    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if arr.max() > 1.5:  # float image stored on a 0..255 scale
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def sanitize_output(arr: np.ndarray) -> np.ndarray:
    """Guarantee the submission contract: float32 (H, W), [0, 1], finite."""
    out = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(out, 0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch-restore .npy frames with LithoNet.")
    parser.add_argument("input_dir", nargs="?", default="input", help="directory of degraded .npy frames")
    parser.add_argument("output_dir", nargs="?", default="output", help="directory for restored .npy frames")
    parser.add_argument("--scale", type=int, default=1, choices=(1, 2, 4),
                        help="upscale factor if inputs are undersampled (default: 1, same resolution)")
    parser.add_argument("--ensemble", action="store_true", help="4-flip self-ensemble (slower, slightly better)")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to model checkpoint")
    args = parser.parse_args(argv)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not in_dir.is_dir():
        print(f"error: input directory not found: {in_dir}", file=sys.stderr)
        return 1
    weights = Path(args.weights)
    if not weights.is_file():
        print(f"error: weights not found: {weights}", file=sys.stderr)
        return 1

    files = sorted(in_dir.glob("*.npy"))
    if not files:
        print(f"error: no .npy files in {in_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)

    from app.inference import Restorer  # deferred: torch import is slow

    restorer = Restorer(weights)
    print(f"LithoNet loaded on {restorer.device} | {len(files)} frame(s) | scale x{args.scale}")

    for path in files:
        t0 = time.time()
        img = to_gray01(np.load(path), path.name)
        restored, _ = restorer.restore(img, scale=args.scale, ensemble=args.ensemble)
        restored = sanitize_output(restored)
        np.save(out_dir / path.name, restored)
        print(f"  {path.name}: {img.shape} -> {restored.shape} in {time.time() - t0:.2f}s")

    print(f"done: {len(files)} restored frame(s) written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
