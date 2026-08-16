"""Procedural generation of semiconductor-style inspection imagery.

Real fab inspection data is proprietary, so LithoLens trains on a synthetic
engine that mimics the structures a review-SEM or optical inspector actually
sees: line/space gratings with line-edge roughness, contact-hole arrays,
SRAM-like cell tilings, Manhattan routing, plus printed defects (particles,
voids, bridges). A rendering pass adds SEM signatures — edge brightening,
material grain, a gentle illumination field and finite probe blur — so the
clean references look like ideal, analysis-ready frames rather than binary
layout masks.

All images are single-channel float32 in [0, 1].
"""

from __future__ import annotations

import numpy as np
import cv2

# Supersampling factor used while drawing, for anti-aliased geometry.
_SS = 2


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def _smooth_field(shape, sigma, rng):
    """Zero-mean, unit-std band-limited noise field."""
    x = rng.standard_normal(shape).astype(np.float32)
    if sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=float(sigma))
    std = float(x.std())
    if std > 1e-8:
        x = (x - float(x.mean())) / std
    return x


def _weighted_choice(rng, items):
    fns, ws = zip(*items)
    ws = np.asarray(ws, dtype=np.float64)
    return fns[int(rng.choice(len(fns), p=ws / ws.sum()))]


# ---------------------------------------------------------------------------
# layout generators (return supersampled float32 layouts in [0, 1])
# ---------------------------------------------------------------------------

def _layout_grating(size, rng):
    """Line/space grating with line-edge roughness (LER)."""
    S = size * _SS
    pitch = rng.uniform(size / 16.0, size / 3.5) * _SS
    duty = rng.uniform(0.35, 0.65)
    theta = float(rng.choice([0.0, 90.0])) if rng.random() < 0.7 else rng.uniform(0.0, 180.0)

    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    t = np.deg2rad(theta)
    u = xx * np.cos(t) + yy * np.sin(t)

    ler_amp = rng.uniform(0.1, 0.9) * _SS
    ler = _smooth_field((S, S), rng.uniform(1.5, 5.0) * _SS, rng) * ler_amp
    layout = (((u + ler) % pitch) < duty * pitch).astype(np.float32)
    return layout


def _layout_contacts(size, rng):
    """Contact/via hole array on a regular grid, with occasional missing holes."""
    S = size * _SS
    pitch = int(rng.uniform(size / 14.0, size / 4.5) * _SS)
    pitch = max(pitch, 6 * _SS)
    radius = rng.uniform(0.22, 0.38) * pitch
    square = rng.random() < 0.3
    jitter = pitch * 0.02
    layout = np.zeros((S, S), np.float32)
    for cy in range(pitch // 2, S + pitch, pitch):
        for cx in range(pitch // 2, S + pitch, pitch):
            if rng.random() < 0.03:  # missing contact
                continue
            x = int(cx + rng.normal(0.0, jitter))
            y = int(cy + rng.normal(0.0, jitter))
            if square:
                r = int(radius)
                cv2.rectangle(layout, (x - r, y - r), (x + r, y + r), 1.0, -1)
            else:
                cv2.circle(layout, (x, y), int(radius), 1.0, -1, lineType=cv2.LINE_AA)
    if rng.random() < 0.5:  # dark holes in bright film, or the inverse
        layout = 1.0 - layout
    return layout


def _layout_cells(size, rng):
    """SRAM-like repeating unit cell, optionally mirrored row to row."""
    S = size * _SS
    cw = int(rng.uniform(size / 10.0, size / 3.5) * _SS)
    ch = int(rng.uniform(size / 10.0, size / 3.5) * _SS)
    cw, ch = max(cw, 8), max(ch, 8)
    cell = np.zeros((ch, cw), np.float32)
    for _ in range(int(rng.integers(2, 6))):
        w = int(rng.integers(3, max(4, cw // 2)))
        h = int(rng.integers(3, max(4, ch // 2)))
        x0 = int(rng.integers(0, max(1, cw - w)))
        y0 = int(rng.integers(0, max(1, ch - h)))
        cell[y0:y0 + h, x0:x0 + w] = 1.0 if rng.random() < 0.7 else 0.55
    if rng.random() < 0.5:
        block = np.concatenate([cell, cell[:, ::-1]], axis=1)
    else:
        block = cell
    reps_y = S // block.shape[0] + 1
    reps_x = S // block.shape[1] + 1
    return np.tile(block, (reps_y, reps_x))[:S, :S].copy()


def _layout_routing(size, rng):
    """Random Manhattan interconnect with pads, on multiple gray levels."""
    S = size * _SS
    layout = np.zeros((S, S), np.float32)
    for _ in range(int(rng.integers(6, 18))):
        w = max(2, int(rng.uniform(2.0, 8.0) * _SS))
        level = float(rng.choice([0.55, 0.8, 1.0]))
        x, y = int(rng.integers(0, S)), int(rng.integers(0, S))
        pts = [(x, y)]
        for _seg in range(int(rng.integers(2, 6))):
            if rng.random() < 0.5:
                x = int(rng.integers(0, S))
            else:
                y = int(rng.integers(0, S))
            pts.append((x, y))
        for a, b in zip(pts, pts[1:]):
            cv2.line(layout, a, b, level, w)
    for _ in range(int(rng.integers(2, 8))):  # pads / vias
        r = int(rng.uniform(2.0, 6.0) * _SS)
        x, y = int(rng.integers(0, S)), int(rng.integers(0, S))
        cv2.rectangle(layout, (x - r, y - r), (x + r, y + r), 1.0, -1)
    return layout


def _layout_blank(size, rng):
    """Bare film — keeps the model honest on featureless regions."""
    S = size * _SS
    return np.zeros((S, S), np.float32)


_LAYOUTS = [
    (_layout_grating, 0.30),
    (_layout_contacts, 0.23),
    (_layout_cells, 0.22),
    (_layout_routing, 0.21),
    (_layout_blank, 0.04),
]


# ---------------------------------------------------------------------------
# defects
# ---------------------------------------------------------------------------

def _add_defects(layout, rng):
    """Print particle / void / bridge defects into the layout.

    Defects are part of the ground truth: a restoration model must recover
    them faithfully, never smooth them away.
    """
    S = layout.shape[0]
    for _ in range(int(rng.integers(1, 4))):
        kind = rng.choice(["particle", "void", "bridge"])
        x, y = int(rng.integers(S // 8, 7 * S // 8)), int(rng.integers(S // 8, 7 * S // 8))
        if kind in ("particle", "void"):
            r0 = rng.uniform(2.0, 7.0) * _SS
            ang = np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False)
            rad = r0 * (1.0 + rng.uniform(-0.35, 0.35, ang.shape))
            pts = np.stack([x + rad * np.cos(ang), y + rad * np.sin(ang)], axis=1).astype(np.int32)
            value = float(rng.uniform(0.85, 1.0)) if kind == "particle" else 0.0
            cv2.fillPoly(layout, [pts], value, lineType=cv2.LINE_AA)
        else:  # bridge: a short stray connection
            dx, dy = int(rng.uniform(-1, 1) * 14 * _SS), int(rng.uniform(-1, 1) * 14 * _SS)
            w = max(2, int(rng.uniform(1.5, 4.0) * _SS))
            cv2.line(layout, (x, y), (x + dx, y + dy), 1.0, w)
    return layout


# ---------------------------------------------------------------------------
# SEM-style rendering
# ---------------------------------------------------------------------------

def _sem_render(layout, rng):
    """Map a layout to an SEM-like grayscale frame."""
    lo = rng.uniform(0.08, 0.45)
    hi = lo + rng.uniform(0.3, 0.55)
    img = lo + layout * (hi - lo)

    # secondary-electron edge brightening
    gx = cv2.Sobel(layout, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(layout, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(gx * gx + gy * gy)
    m = float(edges.max())
    if m > 1e-8:
        edges = cv2.GaussianBlur(edges / m, (0, 0), rng.uniform(0.8, 1.6) * _SS / 2.0)
        img = img + rng.uniform(0.1, 0.4) * edges

    # material grain
    img = img + _smooth_field(img.shape, 0.8, rng) * rng.uniform(0.004, 0.018)

    # gentle illumination / charging field
    field = _smooth_field(img.shape, img.shape[0] / 4.0, rng)
    img = img * (1.0 + 0.04 * field)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def generate_clean(size=128, rng=None, defect_prob=0.35, kind=None):
    """Generate one clean reference frame.

    Parameters
    ----------
    size : output side length in pixels (square frame)
    rng : optional ``numpy.random.Generator`` for reproducibility
    defect_prob : probability of printing 1-3 defects into the frame
    kind : force a pattern family: ``grating`` | ``contacts`` | ``cells`` |
           ``routing`` | ``blank`` (default: weighted random)
    """
    rng = np.random.default_rng() if rng is None else rng
    if kind is None:
        fn = _weighted_choice(rng, _LAYOUTS)
    else:
        table = {
            "grating": _layout_grating,
            "contacts": _layout_contacts,
            "cells": _layout_cells,
            "routing": _layout_routing,
            "blank": _layout_blank,
        }
        if kind not in table:
            raise ValueError(f"unknown pattern kind: {kind!r}")
        fn = table[kind]

    layout = fn(size, rng)
    if rng.random() < defect_prob:
        layout = _add_defects(layout, rng)

    img = _sem_render(layout, rng)

    # finite probe size: even a perfect frame is not aliased-sharp
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.6) * _SS)

    # anti-aliased downsample to target size
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_pool(n, size=128, seed=0, defect_prob=0.35):
    """Generate a reproducible pool of clean frames as an (n, size, size) array."""
    rng = np.random.default_rng(seed)
    return np.stack([generate_clean(size, rng, defect_prob) for _ in range(n)])
