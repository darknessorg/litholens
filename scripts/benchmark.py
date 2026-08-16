"""Benchmark LithoNet against classical baselines on a held-out synthetic set.

Produces:
    docs/benchmark.json           raw numbers
    docs/figures/psnr_gain.png    PSNR improvement chart
    docs/figures/qualitative.png  side-by-side crops per severity tier
    (markdown summary printed to stdout)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.inference import Restorer                      # noqa: E402
from lithonet.baselines import restore_bilateral, restore_nlm  # noqa: E402
from lithonet.data import generate_clean                # noqa: E402
from lithonet.degrade import degrade                    # noqa: E402
from lithonet.metrics import psnr, ssim                 # noqa: E402

TIERS = ("mild", "medium", "severe")

# chart palette (validated for dark surfaces, CVD-safe)
C_SURFACE = "#0f1319"
C_PANEL = "#141a22"
C_TEXT = "#eef2f7"
C_TEXT2 = "#9aa6b5"
C_GRID = "#2a3340"
C_NLM = "#d55181"
C_BILATERAL = "#c98500"
C_LITHONET = "#1a9aad"


def build_cases(n, size, seed):
    rng = np.random.default_rng(seed)
    cases = []
    for tier in TIERS:
        for _ in range(n):
            clean = generate_clean(size, rng)
            noisy, params = degrade(clean, rng, severity=tier)
            cases.append({"tier": tier, "clean": clean, "noisy": noisy, "params": params})
    return cases


def run(cases, restorer):
    methods = {
        "degraded": lambda x: x,
        "nlm": restore_nlm,
        "bilateral": restore_bilateral,
        "lithonet": lambda x: restorer.restore(x)[0],
    }
    rows = []
    for case in cases:
        for name, fn in methods.items():
            t0 = time.time()
            out = fn(case["noisy"])
            ms = (time.time() - t0) * 1000.0
            rows.append({
                "tier": case["tier"], "method": name,
                "psnr": psnr(case["clean"], out),
                "ssim": ssim(case["clean"], out),
                "ms": ms,
            })
    return rows


def aggregate(rows):
    agg = {}
    for tier in TIERS:
        agg[tier] = {}
        for method in ("degraded", "nlm", "bilateral", "lithonet"):
            sel = [r for r in rows if r["tier"] == tier and r["method"] == method]
            agg[tier][method] = {
                "psnr": float(np.mean([r["psnr"] for r in sel])),
                "ssim": float(np.mean([r["ssim"] for r in sel])),
                "ms": float(np.mean([r["ms"] for r in sel])),
            }
    return agg


def print_markdown(agg):
    label = {"degraded": "Degraded input", "nlm": "Non-local means",
             "bilateral": "Bilateral + sharpen", "lithonet": "**LithoNet (ours)**"}
    print("\n| Method | " + " | ".join(f"{t.capitalize()} PSNR / SSIM" for t in TIERS) + " |")
    print("|---|" + "---|" * len(TIERS))
    for m in ("degraded", "nlm", "bilateral", "lithonet"):
        cells = [f"{agg[t][m]['psnr']:.2f} dB / {agg[t][m]['ssim']:.3f}" for t in TIERS]
        print(f"| {label[m]} | " + " | ".join(cells) + " |")


def chart_psnr_gain(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("Non-local means", "nlm", C_NLM),
              ("Bilateral + sharpen", "bilateral", C_BILATERAL),
              ("LithoNet", "lithonet", C_LITHONET)]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    fig.patch.set_facecolor(C_SURFACE)
    ax.set_facecolor(C_SURFACE)

    x = np.arange(len(TIERS))
    width = 0.24
    for i, (label, key, color) in enumerate(series):
        gains = [agg[t][key]["psnr"] - agg[t]["degraded"]["psnr"] for t in TIERS]
        bars = ax.bar(x + (i - 1) * (width + 0.02), gains, width,
                      color=color, edgecolor=C_SURFACE, linewidth=2, label=label, zorder=3)
        if key == "lithonet":  # direct-label the headline series only
            for b, g in zip(bars, gains):
                ax.text(b.get_x() + b.get_width() / 2, g + 0.18, f"+{g:.1f}",
                        ha="center", va="bottom", fontsize=10, color=C_TEXT,
                        family="DejaVu Sans Mono")

    tick_labels = [f"{t.capitalize()}\ninput {agg[t]['degraded']['psnr']:.1f} dB" for t in TIERS]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=10, color=C_TEXT2)
    ax.set_ylabel("PSNR gain over degraded input (dB)", fontsize=10, color=C_TEXT2)
    ax.tick_params(colors=C_TEXT2, length=0)
    ax.grid(axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color=C_GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5,
              labelcolor=C_TEXT, ncols=3, bbox_to_anchor=(0, 1.12))
    ax.set_title("Restoration quality by degradation severity",
                 fontsize=12, color=C_TEXT, pad=34, loc="left")

    fig.tight_layout()
    fig.savefig(path, facecolor=C_SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_qualitative(cases, restorer, path, crop=176):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for tier in TIERS:
        picks.append(next(c for c in cases if c["tier"] == tier))

    cols = [("Ground truth", lambda c: c["clean"]),
            ("Degraded input", lambda c: c["noisy"]),
            ("Non-local means", lambda c: restore_nlm(c["noisy"])),
            ("LithoNet", lambda c: restorer.restore(c["noisy"])[0])]

    fig, axes = plt.subplots(len(picks), len(cols), figsize=(9.6, 7.6), dpi=200)
    fig.patch.set_facecolor(C_SURFACE)

    for r, case in enumerate(picks):
        s = case["clean"].shape[0]
        y0 = x0 = (s - crop) // 2
        for c, (title, fn) in enumerate(cols):
            ax = axes[r, c]
            img = fn(case)[y0:y0 + crop, x0:x0 + crop]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(C_GRID)
            if r == 0:
                ax.set_title(title, fontsize=10.5, color=C_TEXT, pad=8)
            if c == 0:
                ax.set_ylabel(case["tier"].capitalize(), fontsize=10.5,
                              color=C_TEXT2, rotation=90, labelpad=8)
            if c > 0:
                ax.set_xlabel(f"{psnr(case['clean'], fn(case)):.1f} dB",
                              fontsize=9, color=C_TEXT2, family="DejaVu Sans Mono", labelpad=4)

    fig.suptitle("Qualitative comparison (center crops)", fontsize=12.5,
                 color=C_TEXT, x=0.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor=C_SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Benchmark restoration methods")
    ap.add_argument("--n", type=int, default=10, help="frames per severity tier")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--weights", type=str, default=str(ROOT / "weights/lithonet_v1.pth"))
    args = ap.parse_args()

    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bench] building {args.n * len(TIERS)} test cases ({args.size}px, seed {args.seed})")
    cases = build_cases(args.n, args.size, args.seed)
    restorer = Restorer(args.weights)

    print("[bench] running methods...")
    rows = run(cases, restorer)
    agg = aggregate(rows)

    # headline latency on a full-size frame
    big = generate_clean(512, np.random.default_rng(1))
    noisy, _ = degrade(big, np.random.default_rng(2), severity="medium")
    _, info = restorer.restore(noisy)
    agg["latency_512"] = info["elapsed_ms"]

    (ROOT / "docs" / "benchmark.json").write_text(json.dumps(agg, indent=2))
    print_markdown(agg)
    print(f"\n[bench] 512x512 single-frame latency: {info['elapsed_ms']:.0f} ms "
          f"({info['tiles']} tiles, {info['device']})")

    chart_psnr_gain(agg, fig_dir / "psnr_gain.png")
    chart_qualitative(cases, restorer, fig_dir / "qualitative.png")
    print(f"[bench] wrote {fig_dir / 'psnr_gain.png'}")
    print(f"[bench] wrote {fig_dir / 'qualitative.png'}")


if __name__ == "__main__":
    main()
