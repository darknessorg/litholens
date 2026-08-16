"""Generate the bundled demo samples (clean reference frames + manifest)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lithonet.data import generate_clean  # noqa: E402

SAMPLES = [
    ("grating_fine", "Fine grating", "grating", 11,
     "Line/space grating with line-edge roughness"),
    ("contact_array", "Contact array", "contacts", 5,
     "Contact-hole array with missing-contact defects"),
    ("cell_matrix", "Cell matrix", "cells", 21,
     "SRAM-like repeating cell tiling"),
    ("routing_layer", "Routing layer", "routing", 3,
     "Manhattan interconnect with pads and vias"),
    ("defect_review", "Defect review", "contacts", 40,
     "Array with printed particle and bridge defects"),
    ("mixed_logic", "Mixed logic", "cells", 33,
     "Dense mixed-geometry logic region"),
]


def main():
    out_dir = Path(__file__).resolve().parent.parent / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for sid, name, kind, seed, desc in SAMPLES:
        rng = np.random.default_rng(seed)
        defect_prob = 1.0 if sid == "defect_review" else 0.35
        img = generate_clean(512, rng, defect_prob=defect_prob, kind=kind)
        path = out_dir / f"{sid}.png"
        cv2.imwrite(str(path), (img * 255.0 + 0.5).astype(np.uint8))
        manifest.append({"id": sid, "name": name, "kind": kind, "description": desc})
        print(f"wrote {path}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
