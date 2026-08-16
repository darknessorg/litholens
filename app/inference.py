"""Inference engine: tiled, optionally self-ensembled LithoNet restoration."""

from __future__ import annotations

import os
import time

import cv2
import numpy as np
import torch

from lithonet.model import load_model


class Restorer:
    """Loads LithoNet weights once and restores arbitrary-size frames.

    Large frames are processed in overlapping tiles blended with a feathered
    window, so memory stays flat and seams are invisible. ``ensemble=True``
    averages predictions over the 4 flip variants (a "self-ensemble") for a
    small quality gain at 4x the compute.
    """

    def __init__(self, weights_path, device=None, threads=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(threads or os.cpu_count() or 2)
        self.model, self.meta = load_model(weights_path, self.device)
        self.weights_path = str(weights_path)

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _forward(self, img: np.ndarray, ensemble: bool) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(img)).view(1, 1, *img.shape).to(self.device)
        if not ensemble:
            y = self.model(x)
        else:
            acc = None
            for hflip in (False, True):
                for vflip in (False, True):
                    t = x
                    if hflip:
                        t = torch.flip(t, dims=[3])
                    if vflip:
                        t = torch.flip(t, dims=[2])
                    o = self.model(t)
                    if vflip:
                        o = torch.flip(o, dims=[2])
                    if hflip:
                        o = torch.flip(o, dims=[3])
                    acc = o if acc is None else acc + o
            y = acc / 4.0
        return y.squeeze(0).squeeze(0).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    @staticmethod
    def _feather_window(tile: int, overlap: int) -> np.ndarray:
        w = np.ones(tile, np.float32)
        if overlap > 0:
            ramp = np.linspace(0.1, 1.0, overlap, dtype=np.float32)
            w[:overlap] = ramp
            w[-overlap:] = ramp[::-1]
        return np.outer(w, w)

    def _tiled(self, img: np.ndarray, ensemble: bool, tile: int, overlap: int):
        h, w = img.shape
        stride = tile - overlap
        window = self._feather_window(tile, overlap)

        def starts(extent):
            if extent <= tile:
                return [0]
            s = list(range(0, extent - tile + 1, stride))
            if s[-1] + tile < extent:
                s.append(extent - tile)
            return s

        out = np.zeros((h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        n = 0
        for y0 in starts(h):
            for x0 in starts(w):
                patch = img[y0:y0 + tile, x0:x0 + tile]
                ph, pw = patch.shape
                res = self._forward(patch, ensemble)
                win = window[:ph, :pw]
                out[y0:y0 + ph, x0:x0 + pw] += res * win
                weight[y0:y0 + ph, x0:x0 + pw] += win
                n += 1
        return out / np.maximum(weight, 1e-8), n

    # ------------------------------------------------------------------ #

    def restore(self, img: np.ndarray, scale: int = 1, ensemble: bool = False,
                tile: int = 384, overlap: int = 32):
        """Restore a float32 [0,1] grayscale frame.

        ``scale`` in {1, 2, 4}: bicubic-upscales first, then restores, which
        turns the network into a blind super-resolver for undersampled frames.
        Returns ``(restored, info)``.
        """
        if img.ndim != 2:
            raise ValueError("expected a single-channel image")
        if scale not in (1, 2, 4):
            raise ValueError("scale must be 1, 2 or 4")

        t0 = time.time()
        work = img.astype(np.float32)
        if scale > 1:
            work = cv2.resize(work, (img.shape[1] * scale, img.shape[0] * scale),
                              interpolation=cv2.INTER_CUBIC)
        h, w = work.shape
        if max(h, w) <= tile:
            out, ntiles = self._forward(work, ensemble), 1
        else:
            out, ntiles = self._tiled(work, ensemble, tile, overlap)

        info = {
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "tiles": ntiles,
            "scale": scale,
            "ensemble": ensemble,
            "device": self.device,
            "height": h,
            "width": w,
        }
        return np.clip(out, 0.0, 1.0).astype(np.float32), info
