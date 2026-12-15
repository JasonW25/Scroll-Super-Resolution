# 2× Upscaler Experiments, Bug Fixes & Ablations (`r1–r10`)

*Consolidated research & ablation log through 2026-12-15.*

---

## 1. Key Physics & Pipeline Bugs Discovered and Fixed

1. **`box(2)` even-kernel half-voxel shift:**
   - Symmetric `pad=[1, 1]` on a length-2 box filter shifted `box2` targets by `(-0.25, -0.25, -0.25)` output voxels relative to the registered native grid.
   - **Fix:** Switched to variance-exact centered Gaussian targets + 3D Catmull-Rom cubic resampling.
2. **Discrete `gauss1d(s)` variance collapse on small kernels:**
   - Point-sampling $\exp(-x^2 / 2s^2)$ collapses for $s < 0.55$ (on `0841`, $\sigma_k = 0.275$ collapsed to actual $\sigma = 0.052$, leaving `2.20×` excess Nyquist power).
   - **Fix:** Replaced with Lindeberg's variance-exact discrete Gaussian $T(n; t) = e^{-t} I_n(t)$ ($t = \sigma_k^2$) in `prepare_pairs.py`.
3. **Under-converged patch registration on `0139` and `0841`:**
   - Single-stage `gauss(2.0)` registration left residual shifts up to `0.16` output voxels on `0139`.
   - **Fix:** 2-stage coarse-to-fine local affine registration (`gauss(3.0)` 50 steps → `gauss(1.5)` 60 steps), reducing mean residual shift to **`< 0.015` output voxels** across all scrolls and matching cross-scroll target power (`0.85–1.15`).
4. **Unwindowed 3D FFT `fsc_hi` artifact:**
   - Periodic wrap-around across opposite faces injected a shared $1/f$ cross-spectrum into unwindowed FFTs, inflating trilinear's `fsc_hi` to `~0.46`.
   - **Fix:** 3D Hann windowing (`upscaler/model.py:evaluate_pairs`) cleanly separates trilinear (`0.025–0.058`) from learned `UNet3DRestorer` (`0.131–0.261`).
5. **5-term DoG `G_5.0` crop-border mismatch (`+2`-vx context halo):**
   - `G_5.0` has radius 18 native voxels; replicate-padding a `64³` crop creates `7×` higher error in the outer 8 fine voxels.
   - **Fix:** Passing a small real-CT context halo (`68³ → 136³ → central 128³` via `upscale_crop(..., ctx_crop=...)`) eliminates the border error during crop-based inference.

---

## 2. Multi-Scanner PSF Calibration (`data/meta/psf_measure.json`)

Measured ESF (`p25`) and relative blur $\sigma_{\text{rel}}$ across 6 scrolls:

| Scroll | Native / Fine (µm) | ESF Native `p25` (native vx) | $\sigma_{\text{rel}}$ (µm) | ESF Fine `p25` (µm) |
| :--- | :---: | :---: | :---: | :---: |
| `0139` | 9.362 / 2.407 | 0.60 | 6.55 | 2.45 |
| `0814` | 9.362 / 2.407 | 0.59 | 6.85 | 2.42 |
| `0841` | 9.366 / 2.402 | 0.53 | 5.80 | 2.59 |
| `0009B` | 8.640 / 2.401 | 0.58 | 5.53 | 2.22 |
| `0846A` | 9.362 / 2.402 | 0.55 | 6.95 | 2.53 |
| `1203` *(z < 0.66 D)* | 9.362 / 2.403 | 0.61 | 6.35 | 2.55 |

**Finding:** Native PSF in *native-voxel units* is nearly identical (`0.53–0.61` vx) across `8.64 µm` and `9.36 µm` scans, so a single upscaler generalizes across both pitches without pitch conditioning. Target PSF $\sigma_t = 0.57$ output voxels (`~2.67 µm`) sits cleanly above every scroll's fine ESF.

---

## 3. Upscaler Architecture & Loss Ablations (`r1–r10`)

### A. Deterministic Architectures (Matched 4-Scroll `v2` Pairs, `4,000` Steps)
Evaluated on voxel metrics and on the public `gambiarra` (`scrollprize/ink_paris4_3d_4.8um_gambiarra`) Judge L (`--ctx 2`, 2 fine-tune seeds `d42/d43` on `PHerc0139`):

| Upscaler | Params | Val `r_all` | Val `fsc_hi` | Judge L `d42 / d43` | **Judge L Mean** | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r7_clean` (`UNet3DRestorer`, 48 ch)** | **3.30M** | `.9277` | `.1310` | `.7250 / .7314` | **`.7282`** | **10.1 win/s** |
| `rst68` (`RstUp3D`, `68³` Restormer) | 8.8M | **`.9300`** | **`.1414`** | `.7251 / .7203` | `.7227` | 4.3 win/s |
| `rst48` (`RstUp3D`, `48³` Restormer) | 8.8M | `.9293` | `.1382` | `.7161 / .7148` | `.7155` | ~4.5 win/s |
| `tx128_dw` (`TxUp3D` window attn) | 5.0M | `.9284` | `.1364` | `.7109 / .7171` | `.7140` | ~3.0 win/s |
| `trilinear` (`2×` baseline) | — | `.8992` | `.0252` | `.6724 / .7005` | `.6864` | — |

- **Takeaway:** Attention/Transformer upscalers (`SwinUp3D`, `TxUp3D`, `RstUp3D`) slightly improve voxel `fsc_hi` (`0.136–0.141` vs `0.131`), **but lose on downstream ink AUC** (`-0.0055` to `-0.014` on Judge L) while running `2.3–3.3×` slower.
- **Additional ablations that gave zero or negative gain over `r7_clean`:**
  - Dropping the `DoG` input channel (`--no-dog`): `0.6416` vs `0.6604` on `judge_tri` (`P=0.00`). Keep `[z, DoG(z)]`.
  - Wider `UNet3DRestorer` (`64` ch), residual skips in `ConvBlock3D`, `2×` voxel-shuffle head, and Restormer bottleneck blocks (`0.0000` gain).
  - Heavy high-frequency forcing (`PatchGAN`, perceptual decoder matching, `--fft-w`, `--hess-w`): forces single-sample phase commitment (`1 - FSC²` variance), creating false micro-edges.

### B. 6-Scroll Expansion & `r10` Tracks
Expanding to 6 scrolls (`+0846A, +1203` strictly z-capped `< 0.66 * D`) and testing pure-CT surface/anomaly weighting (`--surf-anom-w 0.5`), strictly-local Otsu normalization (`r10_otsu68`), and 4-step residual rectified flow (`r10_flow`):

- **`r10_v3_base`** (`UNet3DRestorer` on 6 scrolls, unweighted): `0.7182` Judge L mean (`0.7244 / 0.7119`).
- **`r10_v3_surfanom`** (`UNet3DRestorer` + `--surf-anom-w 0.5` on 6 scrolls): **`0.7275`** Judge L mean (`0.7316 / 0.7233`), matching `r7_clean` (`0.7282`) at the exact same `3.30M` inference speed.
- **`r10_otsu68`**: `0.7188` (`d42`), slightly behind `z`-scored `r7_clean` / `r10_v3_surfanom`.
- **`r10_flow`**: slower multi-step sampling and worse early Judge L metrics; dropped.

---

## 4. Real-Native `8.64–9.366 µm` 8-Scroll Evaluation (Dec 14–15)

To avoid the `>5×` sharpness bias of synthetic `2.4 µm → 9.6 µm` downscales, all finalists were evaluated by fine-tuning a separate downstream 3D ink detection model for `1,000` steps strictly on **real native `8.64–9.366 µm` scans** across 8 scrolls (4 seen during upscaler training: `0139, 0814, 0841, 0009B`; 4 unseen: `0846A, 0211, 0306B, 0343`) plus a held-out `1,370`-window `PHerc0139` benchmark:

| Rank | Upscaler | `@0` | `@500` | **Macro `@1k`** | Core-4 `@1k` | Unseen-4 `@1k` | Min Scroll | `0139` Judge |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`r7_clean`** (`4s` UNet) | `.6536` | `.6983` | **`0.7153`** | `.7390` | **`.6917`** | **`.5870`** | **`0.6684`** |
| **#2** | **`r10_v3_surfanom`** (`6s` UNet) | **`.6659`** | **`.7022`** | **`0.7143`** | **`.7422`** | `.6864` | `.5791` | `0.6613` |
| #3 | `2×` Trilinear | `.5506` | `.6651` | `0.6896` | `.7056` | `.6736` | `.5787` | `0.6475` |
| #4 | Native `9 µm` (no `2×` upsampling) | `.5643` | `.5867` | `0.5773` | `.6233` | `.5313` | `.4783` | `0.5496` |

### Key Conclusions
1. **Plain `3.30M` cuDNN `UNet3DRestorer` (`r7_clean` & `r10_v3_surfanom`) wins on both accuracy and speed:** Both beat `2×` trilinear by **`+0.025–0.026` macro AUC** (`+0.033–0.037` on core-4) at minimal inference overhead.
2. **Why `2×` upscaling matters at `9 µm`:** Without `2×` upsampling (`0.5773` vs `0.6896` trilinear and `0.7153` `r7_clean`), a downstream 3D ink model operating on `~1`-voxel-thick `9 µm` sheets loses `>0.13` ROC-AUC compared to operating on `r7_clean`-upscaled `~4.5–4.7 µm` volumes.
