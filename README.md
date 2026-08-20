# LithoLens

**Blind restoration of degraded semiconductor inspection imagery — denoise, deblur and
super-resolve noisy, low-resolution frames into analysis-ready outputs, with the
metrics to prove it.**

Built for **Problem Statement #1 — AI-Based Restoration of Degraded Images (KLA)**.

![LithoLens console](docs/screenshots/console.png)

---

## Demo

![LithoLens demo](docs/demo_preview.gif)

The full 90-second walkthrough — reference frames, the degradation lab, restoration,
split-view comparison, pixel zoom, severe-tier recovery, classical-baseline
comparison and report export — is in **[docs/demo.mp4](docs/demo.mp4)**.

## The problem

High-throughput wafer inspection trades image quality for speed. Cutting dwell time or
pixel density multiplies tool throughput, but the frames that come off the detector are
photon-starved, blurred and undersampled: shot noise from low electron dose, defocus and
stage drift, raster banding, aggressive decimation. Those artifacts bury exactly the
things an inspection line exists to find — line-edge roughness, sub-pixel bridges,
missing contacts.

LithoLens turns those degraded frames back into analysis-ready images: it suppresses
noise, recovers fine spatial detail, reconstructs resolution — and it does so quickly,
on CPU, with reproducible quality numbers rather than vibes.

## What's in the box

| Piece | Description |
|---|---|
| **LithoNet** | A compact (1.55 M parameter) residual channel-attention U-Net that performs *blind* restoration: one model handles unknown mixtures of noise, blur, undersampling, banding and compression. Ships pre-trained. |
| **Synthetic wafer data engine** | Procedural generator for SEM-style inspection frames (gratings with line-edge roughness, contact arrays, SRAM-like cells, Manhattan routing, printed defects) plus a physics-inspired degradation pipeline. No proprietary fab data needed — the entire training set is generated on the fly. |
| **Inspection console** | A hand-built web UI: drag-and-drop restoration, before/after split viewer with pixel zoom, a degradation lab for controlled experiments, live PSNR/SSIM against ground truth, exportable comparison reports. |
| **REST API** | `POST /api/restore`, `POST /api/simulate`, plus health and sample endpoints. Interactive docs at `/api/docs`. |
| **Benchmark + tests** | A reproducible benchmark against classical methods and a 47-test pytest suite covering data, model, metrics, tiling and API. |

## Quickstart

Requires Python 3.10+.

```bash
# Linux / macOS
./run.sh

# Windows
run.bat
```

The script creates a virtual environment, installs dependencies and serves the console
at **http://localhost:8000**. First run takes a few minutes (PyTorch download).

Manual setup, if you prefer:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # add --extra-index-url https://download.pytorch.org/whl/cpu for the smaller CPU-only torch
python -m uvicorn app.main:app --port 8000
```

Docker:

```bash
docker build -t litholens . && docker run -p 8000:8000 litholens
```

**60-second demo:** open the console → click a reference frame (it is automatically
corrupted by the Degradation Lab recipe) → press **R**. Drag the split divider, hold
**Space** to flash back to the input, scroll to inspect pixels, and read the PSNR/SSIM
gain on the right. *Restore → Engine* also switches to classical baselines (non-local
means, bilateral) for an honest side-by-side.

## Batch restoration entry point (`run.py`)

`run.py` is the submission entry script: it restores every `.npy` frame in a
directory, offline, with the bundled weights.

```bash
pip install -r requirements.txt
python run.py <input_dir> <output_dir>     # defaults: ./input ./output
```

What it guarantees:

- Reads **all `.npy` files** from the input directory. Accepts `(H, W)`,
  `(H, W, 1)` or `(H, W, 3)` arrays, integer or float dtypes (auto-normalized).
- **Creates the output directory** if it does not already exist.
- Writes **one restored `.npy` per input, with the same filename**.
- Outputs are **float32 grayscale arrays of shape `(H, W)`**, values within
  **`[0, 1]`**, containing **no NaN or Inf**.
- Output resolution matches the input by default; `--scale 2` or `--scale 4`
  bicubic-upscales undersampled frames to the target resolution before
  restoration. `--ensemble` adds the 4-flip self-ensemble for a small
  quality gain.
- **Fully offline**: model weights ship in the repo
  (`weights/lithonet_v1.pth`), so no internet access, API keys, extra model
  downloads, user interaction or manual configuration are needed. The device
  is picked automatically: **NVIDIA GPU (CUDA) when available**, else CPU.

## How it works

### 1. A synthetic data engine instead of a dataset

Real inspection data is proprietary, so LithoLens *manufactures* its training
distribution:

- **Layout synthesis** — line/space gratings with correlated line-edge roughness,
  contact/via arrays (with missing contacts), mirrored SRAM-style cell tilings,
  Manhattan interconnect, bare film.
- **Defect printing** — particles, voids and bridges are drawn into the *ground truth*,
  which forces the network to treat defects as signal to preserve, never noise to erase.
  A restoration tool that hallucinates away killer defects is worse than useless; this
  is a first-class design constraint.
- **SEM rendering** — secondary-electron edge brightening, material grain, gentle
  charging/illumination fields, finite probe blur.
- **Degradation model** — every training pair gets a fresh random recipe: Gaussian /
  anisotropic / motion blur, 2–4× undersampling with naive re-upsampling, Poisson shot
  noise down to ~15 e⁻/px, additive readout noise, per-row scan banding, salt-and-pepper
  hits and JPEG transport artifacts (`lithonet/degrade.py`). Recipes are parameterized
  and reproducible.

Because both sides of every pair are synthesized, supervision is *perfect* and
unlimited — and the same engine doubles as the console's Degradation Lab and the
benchmark's test-set generator (held-out seeds).

### 2. LithoNet

A residual channel-attention U-Net built for CPU-speed inference (`lithonet/model.py`):

- The frame is **pixel-unshuffled to half resolution** before the first convolution —
  4× less full-resolution compute — and re-assembled by a sub-pixel shuffle at the end.
- Three scales (32/64/128 channels) of **residual channel-attention blocks**; the
  attention lets the network modulate per-channel gain with degradation strength,
  which is what makes a single *blind* model practical.
- A **global residual connection**: the network predicts a correction, so flat regions
  pass through untouched and it can never invent large-scale structure.
- Charbonnier + Sobel-gradient loss for crisp edges; EMA weights; ~1.55 M parameters,
  ~6 MB on disk.

For frames larger than one tile, inference runs as **feather-blended overlapping
tiles** (seam-free, constant memory); an optional **self-ensemble** averages the four
flip orientations for a final quality nudge. `scale=2/4` bicubic-upscales first and
lets the model deconvolve the interpolation — blind super-resolution for undersampled
frames.

### 3. Measurement, not vibes

Every restoration reports **PSNR / SSIM against ground truth** whenever the reference
is known (lab flow), plus reference-free estimates (wavelet noise σ, correction RMS)
when it is not. The console's comparison report exports a labeled side-by-side PNG
with the numbers burned in.

## Results

Held-out synthetic test set (30 frames, 256×256, seed 2026 — never seen in training),
mean over 10 frames per tier:

| Method | Mild PSNR / SSIM | Medium PSNR / SSIM | Severe PSNR / SSIM |
|---|---|---|---|
| Degraded input | 25.70 dB / 0.543 | 20.94 dB / 0.403 | 16.90 dB / 0.249 |
| Non-local means | 30.33 dB / 0.848 | 25.17 dB / 0.774 | 22.06 dB / 0.659 |
| Bilateral + sharpen | 29.76 dB / 0.818 | 22.83 dB / 0.550 | 17.12 dB / 0.270 |
| **LithoNet (ours)** | **35.48 dB / 0.955** | **31.03 dB / 0.935** | **27.81 dB / 0.873** |

LithoNet clears the strongest classical baseline by **+5.2 to +5.9 dB** at every
severity, recovers **+9.8 to +10.9 dB** over the degraded input, and holds SSIM at
0.87+ even under severe corruption. Single-frame latency on a plain 2-core CPU:
**~0.75 s at 512×512** (4 feathered tiles); GPU inference is real-time.

![PSNR gain](docs/figures/psnr_gain.png)

![Qualitative comparison](docs/figures/qualitative.png)

Reproduce with:

```bash
python scripts/benchmark.py
```

## Testing

```bash
python -m pytest tests -q
```

47 tests cover the data engine (reproducibility, severity ordering, value ranges), the
model (shape preservation on arbitrary sizes, checkpoint round-trips, parameter
budget), metrics (known-value PSNR, SSIM bounds, noise-estimate tracking), the
inference engine (tiled == whole-frame equivalence, *restoration actually improves
PSNR*), and the API (all endpoints, error paths, malformed uploads).

## Training

The shipped weights were trained with:

```bash
python -m lithonet.train --iters 6000 --batch 16 --lr 2.5e-3 --out weights/lithonet_v1.pth
```

Training is fully self-contained (no dataset download) and runs anywhere PyTorch does —
the checkpoint above trains in under an hour on a 2-core CPU box, and scales up
trivially on GPU (`--iters 40000 --batch 32` recommended). The trainer keeps the best
of raw/EMA weights by validation PSNR on a fixed mixed-severity set.

## Project structure

```
litholens/
├── run.py                  batch .npy restoration entry point (submission format)
├── app/
│   ├── main.py             FastAPI server + REST API
│   ├── inference.py        tiled / ensembled inference engine
│   └── static/             the console (hand-built HTML/CSS/JS, no frameworks)
├── lithonet/
│   ├── data.py             procedural wafer-pattern generator + SEM rendering
│   ├── degrade.py          physics-inspired degradation pipeline
│   ├── model.py            LithoNet architecture
│   ├── train.py            self-contained trainer
│   ├── metrics.py          PSNR / SSIM / noise σ / sharpness
│   └── baselines.py        classical methods for benchmarking
├── weights/lithonet_v1.pth pre-trained checkpoint (ships in repo)
├── samples/                bundled reference frames
├── scripts/                benchmark + sample generation
├── tests/                  pytest suite (47 tests)
└── docs/                   figures, screenshots, presentation
```

## API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | service + model status, parameter count, val PSNR |
| `/api/samples` | GET | bundled reference frames (manifest) |
| `/api/samples/{id}` | GET | one reference frame as PNG |
| `/api/simulate` | POST | apply a controlled degradation recipe (multipart: `file`, `blur_sigma`, `down`, `photons`, `gauss_sigma`, `scan_amp`, `jpeg_q`, `seed`) |
| `/api/restore` | POST | restore a frame (multipart: `file`, optional `reference`, `method` = `lithonet` \| `nlm` \| `bilateral`, `scale` = 1 \| 2 \| 4, `ensemble`) |

Interactive documentation: `http://localhost:8000/api/docs`.

## Honest limitations & where this goes next

- The model is trained purely on the synthetic engine. It transfers to imagery with
  similar statistics, but production deployment would fine-tune on real tool data —
  the training loop already supports drop-in image folders via the pool generator.
- PSNR-optimal training slightly favors smoothness; a perceptual/GAN fine-tune stage
  is the natural next step for texture-critical review use-cases.
- Roadmap: per-pixel uncertainty maps (flagging regions the model is unsure about, so
  downstream ADC never trusts hallucinated pixels), ONNX/TensorRT export for edge
  deployment on tool controllers, and a defect-detection head that consumes the
  restored frame directly.

## License

MIT — see [LICENSE](LICENSE).
