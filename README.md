# Vesuvius Scroll 2× 3D CT Upscaler (`~9 µm → ~4.5–4.7 µm`)

Self-contained PyTorch implementation, pretrained weights, training pipeline, and experiment notes for **2× 3D super-resolution of native `8.64–9.366 µm` (1.2 m / 113–116 keV) Herculaneum scroll CT scans** toward `2.4 µm`-calibrated (`σ_t = 0.57` output voxels) sub-Nyquist papyrus detail.

---

## Why This Exists

1. **Standard `4×` / `2×` block-averages are 3.8–5.3× too sharp:** Comparing real `1.2 m / 113 keV` overview scans (`PHerc0139`, `0814`, `0841`) against their `0.2 m / 77–78 keV` `2.4 µm` counterparts shows that synthetic block-averages retain `3.7–5.3×` more high-frequency power than real native scans.
2. **1.2 m Fresnel phase-contrast overshoot:** In the `0.08–0.18` cy/vx mid-band (papyrus sheet/gap scale), native `1.2 m` scans have *excess* amplitude (`W_opt = 0.84–0.90`), while real structural signal survives up to `~0.40` cy/vx (`FSC = 0.60–0.88`). Naive sharpening/deconvolution boosts the mid-band phase halo and degrades correlation.
3. **2× sub-voxel super-resolution helps downstream ink & sheet models:** On native `9 µm` scans, a papyrus/ink layer is only `~1` voxel thick. Upscaling `2×` with a 5-term DoG inverse-filter stem + 3D U-Net (`3.30M` params) recovers genuine sub-Nyquist structure (`Hann FSC > 0.5 cy/vx`) and substantially improves downstream 3D ink detection over `2×` trilinear interpolation and pure `9 µm` native baselines.

---

## Shipped Checkpoints (`weights/`)

All six checkpoints share the same 3-level `UNet3DRestorer` architecture (`2`-channel `[z, DoG(z)]` input, `head='tri'`, compatible with both PyTorch and `--backend ufsm`) at `base_ch = 48`, `32`, or `16`:

| Checkpoint | Params / Size | Training Data | Loss | Best Use Case |
| :--- | :---: | :--- | :--- | :--- |
| **`weights/r7_clean.pt`** *(Max-accuracy 48-ch)* | `3.303M` (`12.6 MiB`) | 4 scrolls (`0139, 0814, 0841, 0009B`; 507 train / 89 val) | `L1 + 0.5 * grad3d` | **#1 overall** across held-out scrolls (`0.7153` 8-scroll macro AUC; `0.6684` held-out `0139` judge) |
| **`weights/r10_v3_surfanom.pt`** | `3.303M` (`12.6 MiB`) | 6 scrolls (`+0846A, +1203`; 758 train / 134 val) | Surface-gradient + papyrus-anomaly weighted `L1 + 0.5 * grad3d` | **#1 on core 4 scrolls** (`0.7422` vs `0.7390`), `#2` overall (`0.7143`) |
| **`weights/r7_lite32.pt`** *(Balanced Lite)* | `1.469M` (`5.62 MiB`) | 4 scrolls (`0139, 0814, 0841, 0009B`) | `L1 + 0.5 * grad3d` | **Ties `r7_clean` voxel metrics** (`0.9277` `r_all`, `0.1294` `fsc_hi`) at **`2.56×` faster** `ufsm` (`46.6 ms` `96³`, `~1.07 GB` VRAM) |
| **`weights/r7_lite16.pt`** *(Default in `upscale.py`)* | `0.368M` (`1.42 MiB`) | 4 scrolls (`0139, 0814, 0841, 0009B`) | `L1 + 0.5 * grad3d` | **Maximum speed & low VRAM** (**`16.3 ms`** `96³` / `54.3 MVox/s` in `ufsm`, `~558 MiB` VRAM; **`0.7146`** 8-scroll macro AUC even zero-shot) |
| **`weights/v2e_lite16.pt`** *(Best 16-ch for the original scans)* | `0.368M` (`1.42 MiB`) | 4 scrolls (`0139, 0814, 0841, 0009B`) | `0.5 *` ground truth `+ 0.5 *` distillation from `r7_clean` (each `L1 + 0.5 * grad3d`) | **Original (pre-`vctomo`) `8.64-9.366 µm` volumes**, at `r7_lite16` speed |
| **`weights/v2e_lite16_vctomo.pt`** *(For the `vctomo` scans)* | `0.368M` (`1.42 MiB`) | 4 scrolls (`0139, 0814, 0009B, 1203`), `vctomo` inputs | Same recipe, teacher = a 48-ch `r7_clean`-style model trained on `vctomo` pairs | **The `*-vctomo-*` volumes published December 2026 only** |
| **`weights/v2e_lite16_hybrid.pt`** *(For mixing both kinds of scan)* | `0.368M` (`1.42 MiB`) | Original pairs (`0139, 0814, 0841, 0009B`) + `vctomo` pairs (`0139, 0814, 0009B, 1203`), 50/50 | Same recipe, each scan type distilled from its own teacher | **Mixed training sets**: one upscaler for original and `vctomo` volumes together, until every scroll has a `vctomo` build |

### Which one for which scan?

The `vctomo` reconstructions arrive already sharpened, so they need their own weights. Look for `vctomo` in the volume name: if it is there, use `v2e_lite16_vctomo.pt`; if not, use `v2e_lite16.pt`.

**Training on both kinds at once? Use `v2e_lite16_hybrid.pt`.** Not every scroll has a `vctomo` build yet (`0841`, for example), so a training set may have to mix original and `vctomo` volumes. The hybrid handles both, so the downstream model sees one upscaler throughout. It is a stopgap: once every scroll you use has a `vctomo` build, switch to `v2e_lite16_vctomo.pt`. If all your volumes are original scans, stay with `v2e_lite16.pt`.

Scores against the real `2.4 µm` scan on 91 patches from held-out regions, averaged over `0139`, `0814`, `0009B` and `1203`:

| Input scan | Upscaler | `r_all` | `r_pap` | `grad_r` | `fsc_hi` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Original | `2×` trilinear | `0.888` | `0.690` | `0.549` | `0.025` |
| Original | **`v2e_lite16`** | **`0.917`** | **`0.755`** | **`0.692`** | **`0.117`** |
| Original | `v2e_lite16_vctomo` | `0.903` | `0.715` | `0.634` | `0.092` |
| Original | **`v2e_lite16_hybrid`** | **`0.918`** | **`0.756`** | **`0.693`** | **`0.119`** |
| `vctomo` | `2×` trilinear | `0.925` | `0.785` | `0.700` | `0.036` |
| `vctomo` | `v2e_lite16` | `0.932` | `0.797` | `0.752` | `0.119` |
| `vctomo` | **`v2e_lite16_vctomo`** | **`0.944`** | **`0.824`** | **`0.774`** | **`0.171`** |
| `vctomo` | **`v2e_lite16_hybrid`** | **`0.944`** | **`0.824`** | **`0.774`** | **`0.167`** |

Downstream check: one fixed ink model, trained on original scans upscaled with `v2e_lite16`, scored on 6 scrolls (mean AUC). On original scans the hybrid gives `0.816` against `0.823` for `v2e_lite16`, with most of the gap from one scroll (`0343`). On `vctomo` scans it gives `0.819` against `0.821` for `v2e_lite16_vctomo`, which is within noise.

These numbers use a different patch set from the benchmarks below, so compare them only with each other. The two single-scan models trained for 12,000 steps and the hybrid for 24,000 (about 12,000 per scan type), all with re-parameterised convolutions (folded into the plain U-Net afterwards) and weight averaging (EMA `0.999`). `train.py` does not include that distillation recipe yet, so it cannot reproduce these three files.

---

## Example

![PHerc0009B: native vs trilinear vs r7_clean](docs/images/0009B_upscale_comparison.png)

A 128³ patch of the PHerc0009B 8.64 µm scan, with its corner at zyx `3712, 3840, 3712`, shown as three mid-planes (xy, xz, yz).
- **Left: native 8.64 µm.** Each voxel is enlarged to 2×2 pixels.
- **Middle: trilinear 2×** to 4.32 µm.
- **Right: `weights/r7_clean.pt`** 2× to 4.32 µm.

All three columns share one contrast window. 0009B is one of r7_clean's training scrolls, so this is an in-sample illustration, not a held-out result.

## Quick Start

### 1. Install
```bash
pip install -r requirements.txt

# Optional: build the standalone C/CUDA Tensor-Core backend (zero PyTorch runtime overhead)
# Builds multi-arch fatbin for RTX 30xx/40xx (sm_80/86/89) + RTX 50xx Blackwell (sm_120a MXFP8)
make
```

### 2. Run Inference (`upscale.py`)

**Upscale a `.npy`, `.npz`, `.tif`/`.tiff`, or `.zarr` volume (`2×`):**
```bash
# Defaults to weights/r7_lite16.pt and auto-uses ufsm (fp16) if built & CUDA sm_80+ compatible (else PyTorch)
python upscale.py --input chunk.npy --output chunk_2x.npy

# Use the full 48-ch model or force PyTorch backend
python upscale.py --input chunk.npy --ckpt weights/r7_clean.pt --output chunk_2x.npy
python upscale.py --input chunk.npy --backend torch --output chunk_2x.npy
# On RTX 50-series Blackwell (sm_120a, CUDA >= 12.8), optionally enable MXFP8:
python upscale.py --input chunk.npy --backend ufsm --ufsm-prec mxfp8 --output chunk_2x.npy

# New vctomo reconstructions: use the weights trained on them
python upscale.py --input vctomo_chunk.npy --ckpt weights/v2e_lite16_vctomo.pt --output chunk_2x.npy

# Mixed original + vctomo training sets: one upscaler for both
python upscale.py --input chunk.npy --ckpt weights/v2e_lite16_hybrid.pt --output chunk_2x.npy

# Using the 6-scroll surface+anomaly checkpoint on a Zarr ROI -> uint8 TIFF
python upscale.py --input scroll.zarr --roi 1000:1128,2000:2128,2000:2128 \
  --ckpt weights/r10_v3_surfanom.pt --out-dtype uint8 --output chunk_2x.tif

# Output 2 channels [trilinear_z, upscaled_z] for downstream networks
python upscale.py --input chunk.npy --two-channel --output chunk_2ch.npy

# Pure-math 1x 5-term DoG sharpening (zero model weights)
python upscale.py --input chunk.npy --mode dog --output chunk_1x_dog.npy
```

**Python API (Volume & Context-Halo Crop Modes):**
```python
from upscale import upscale_volume, upscale_crop
from upscaler import load_upscaler

# 1. Seam-free 3D Hann-tiled volume upscaling
vol_2x = upscale_volume(vol_np, ckpt_path="weights/r7_clean.pt", tile=96, overlap=24)

# 2. Crop + context halo mode (68^3 native -> 136^3 -> central 128^3, avoids DoG edge error)
model, cfg = load_upscaler("weights/r7_clean.pt", device="cuda:0")
out_128 = upscale_crop(ct_64, model, use_dog=True, ctx_crop=ct_68)
```

---

## Reproducing Training (`prepare_pairs.py` + `train.py`)

1. **Download & register PSF-matched pairs from Vesuvius S3** (uses `data/meta/`):
```bash
# 4-scroll set for r7_clean (~15 GB raw + ~16 GB cached 256^3 fp16 pairs)
python prepare_pairs.py --scrolls 0139,0814,0841,0009B --sigma-t 0.57

# Full 6-scroll set for r10_v3_surfanom (1203 strictly z-capped < 0.66 * D)
python prepare_pairs.py --scrolls 0139,0814,0841,0009B,0846A,1203 --sigma-t 0.57
```

2. **Train from scratch (`4,000` steps, `torch.compile + bf16`, ~5–18 min on RTX 5060 Ti / ~40 min on RTX 3060 for 48 ch):**
```bash
# Reproduce weights/r7_clean.pt (48 ch) or Lite variants (32 ch / 16 ch)
python train.py --preset r7_clean --out runs/r7_clean.pt
python train.py --preset r7_lite32 --out runs/r7_lite32.pt
python train.py --preset r7_lite16 --out runs/r7_lite16.pt

# Reproduce weights/r10_v3_surfanom.pt
python train.py --preset r10_surfanom --out runs/r10_v3_surfanom.pt

# Evaluate an existing checkpoint on the held-out region split
python train.py --preset r7_clean --eval-only weights/r7_clean.pt
```

---

## Benchmark Summary

### 1. Real-Native `8.64–9.366 µm` 8-Scroll Downstream Ink Evaluation (`1,000`-step fine-tunes)
Evaluated with a separate downstream 3D ink detection model fine-tuned identically on real native `8.64–9.366 µm` scans across 8 scrolls (`4` seen + `4` unseen) and a clean `1,370`-window `PHerc0139` test set:

| Upscaler | Macro AUC (8 scrolls) | Core-4 AUC | Unseen-4 AUC | Min Scroll AUC | `PHerc0139` Judge |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r7_clean` (4s UNet, 48 ch)** | **`0.7153`** | `0.7390` | `0.6917` | `0.5870` | **`0.6684`** |
| **`r7_lite16` (4s Ultra-Lite 16 ch, zero-shot swap\*)** | **`0.7146`** | `0.7323` | **`0.6969`** | **`0.5931`** | `0.6645` |
| **`r10_v3_surfanom` (6s UNet, 48 ch)** | **`0.7143`** | **`0.7422`** | `0.6864` | `0.5791` | `0.6613` |
| `2×` Trilinear baseline | `0.6896` | `0.7056` | `0.6736` | `0.5787` | `0.6475` |
| Native `9 µm` (no `2×` upsampling) | `0.5773` | `0.6233` | `0.5313` | `0.4783` | `0.5496` |

*\*`r7_lite16` was evaluated by hot-swapping `r7_clean.pt → r7_lite16.pt` at inference time on the `r7_clean`-fine-tuned downstream ink detector with zero retraining (`-0.0007` macro AUC, `+0.0052` on the 4 unseen scrolls).*

### 2. Public `gambiarra` Judge L (`--ctx 2`, 2 seeds) & Voxel/Spectral Metrics
- **Public `gambiarra` Judge L (`PHerc0139`, 2 seeds):** `r7_clean` **`0.7282`** vs `r10_v3_surfanom` **`0.7275`** vs `rst68` (`8.8M` 3D Restormer) `0.7227` vs `2×` trilinear `0.6864`.
- **8-scroll native benchmark (6k-step `gambiarra`, `--ctx 2`):** `r7_clean` **`0.6796`** macro AUC (`+0.0423` over trilinear `0.6373`, `+0.09–0.11` on `0841`, `0139`, `0306B`).
- **Held-out voxel/spectral metrics (4-scroll region split):** `r_all = 0.9277` (vs `0.8992` trilinear), `r_pap = 0.7615` (vs `0.6932`), `grad_r = 0.7251` (vs `0.5766`), Hann-windowed sub-Nyquist `fsc_hi = 0.1310` (vs `0.0252`).

### 3. Inference Speed, VRAM & Parity (RTX 5060 Ti 16 GB)
Multi-arch fatbin supports RTX 30xx/40xx/A100/L4 (`sm_80`/`sm_86`/`sm_89`) and RTX 50xx Blackwell (`sm_120a`):

| Model / Backend | `96³ → 192³` Time / VRAM | `128³ → 256³` Time / VRAM | Corr vs FP32 | Held-out `r_all / r_pap / fsc_hi` (89 patches) |
| :--- | :---: | :---: | :---: | :---: |
| **`r7_lite16` (`16` ch) + `ufsm fp16`** (`auto`) | **`16.3 ms`** (`54.3 MVox/s`) / **`~558 MiB`** | **`41.0 ms`** (`51.2 MVox/s`) / **`~1.30 GB`** | **`1.000000`** | **`0.9268 / 0.7589 / 0.1252`** (`8.1s` total) |
| `r7_lite16` (`16` ch) + `torch bf16 --compile` | `69.3 ms` (`12.8 MVox/s`) / `1.67 GB` res | `164.2 ms` (`12.8 MVox/s`) / `3.86 GB` res | `0.999999` | `0.9268 / 0.7590 / 0.1252` (`21.7s` eager) |
| **`r7_lite32` (`32` ch) + `ufsm fp16`** (`auto`) | **`46.6 ms`** (`19.0 MVox/s`) / **`~1.07 GB`** | **`113.4 ms`** (`18.5 MVox/s`) / **`~2.50 GB`** | **`1.000000`** | **`0.9277 / 0.7611 / 0.1294`** (`14.5s` total) |
| `r7_lite32` (`32` ch) + `torch bf16 --compile` | `117.6 ms` (`7.52 MVox/s`) / `3.29 GB` res | `279.6 ms` (`7.50 MVox/s`) / `7.62 GB` res | `0.999999` | `0.9277 / 0.7611 / 0.1295` (`35.5s` eager) |
| **`r7_clean` (`48` ch) + `ufsm fp16`** (`auto`) | **`119.4 ms`** (`7.41 MVox/s`) / **`~1.59 GB`** | **`290.4 ms`** (`7.22 MVox/s`) / **`~3.71 GB`** | **`1.000000`** | **`0.9277 / 0.7615 / 0.1311`** (`30.2s` total) |
| `r7_clean` (`48` ch) + `ufsm bf16` | `119.6 ms` / `~1.59 GB` | `290.2 ms` / `~3.71 GB` | `1.000000` | `0.9277 / 0.7615 / 0.1310` |
| `r7_clean` (`48` ch) + `ufsm mxfp8` (`sm_120a`) | `204.7 ms` / `~1.59 GB` | `491.5 ms` / `~3.71 GB` | `0.999991` | `0.9277 / 0.7614 / 0.1309` |
| `r7_clean` (`48` ch) + `torch bf16 --compile` | `148.8 ms` (`5.94 MVox/s`) / `4.93 GB` res | — | `0.999994` | — |
| `r7_clean` (`48` ch) + `torch bf16` (eager) | `278.6 ms` (`3.18 MVox/s`) / `8.32 GB` res | **OOM** (`>15.5 GB` single-pass) | `0.999993` | `0.9277 / 0.7615 / 0.1310` (`139.4s` 2-slab) |

---

## Experiment Docs (`docs/`)
- [`docs/01_downscaling_psf_study.md`](docs/01_downscaling_psf_study.md) — `2.4 µm → ~9.4 µm` PSF calibration study
- [`docs/02_sharpening_and_1x_2x_sr.md`](docs/02_sharpening_and_1x_2x_sr.md) — FSC/Wiener physics, 5-term DoG filter, and 1×/2× restoration
- [`docs/03_upscaler_experiments_and_ablations.md`](docs/03_upscaler_experiments_and_ablations.md) — Full `r1–r10` ablations, bug fixes, architecture comparisons, and real-native results

## License & Credits
Code: MIT (`LICENSE`). Optional C/CUDA Tensor-Core forward kernels (`csrc/ufsm_upscaler.cu`) are adapted from [`SuperOptimizer/ufsm`](https://github.com/SuperOptimizer/ufsm) (MIT License). CT volumes and labels come from the [Vesuvius Challenge](https://scrollprize.org/) open-data bucket; please follow their data terms and cite them.
