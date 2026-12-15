# Downscaling 2.4 µm → ~9.6 µm to Match Native Overview Scans

*Study date: 2026-12-01 (validated on 3 scrolls 2026-12-02).*

## Goal
Build a ~9.6 µm volume from a 2.4 µm scan that matches the physical PSF and spectral characteristics of the native 8.6–9.4 µm / 1.2 m / 113–116 keV overview scans.

## Which Scrolls Have Both Resolutions
- **Overview-only scrolls** (`0800`, `0125`, `0813`, ...) only have 8.6–9.4 µm overview scans, taken at 1.2 m and 113–116 keV. None of them has a 2.4 µm scan.
- **Paired scrolls:** `PHerc0139`, `PHerc0814`, and `PHerc0841` each have both a 9.36 µm / 113 keV / 1.2 m scan and a 2.4 µm / 77–78 keV / 0.2 m scan, enabling direct PSF calibration.

## How Standard 9.6 µm Pyramid Level 2 Is Made
The published level 2 of 2.4 µm volumes (e.g., `PHercParis4`) is an **exact 4× block average** of level 0 (`r = 0.99995`, MAD `0.26` grey levels vs direct 4× block averaging).

## Method
1. **Data:** Paired surface patches from `PHerc0139`, `0814`, and `0841` (40 patches per scroll = 120 patches, each `128³` native + `600³` matching 2.4 µm).
2. **Alignment:** Starting from the official `2.4 µm ↔ 9.4 µm` affine transform, each patch is locally refined (shift + small linear correction).
3. **Simulated overview volumes:** Candidate filters are applied to the 2.4 µm data and sampled at the exact real 9.36 µm voxel positions.
4. **Brightness matching:** Monotone binned curve matching absorbs the 77/78 keV vs 113 keV contrast difference.
5. **Scoring:** Correlation, RMSE, and log10 power ratio in `0.15–0.30` and `0.30–0.50` cy/vx bands on the inner `96³`.

## 3-Scroll Surface-Centered Results (120 Patches)

| Method | 0139 corr | 0814 corr | 0841 corr | Fine-detail log ratio (`0139 / 0814 / 0841`) |
| :--- | :---: | :---: | :---: | :---: |
| Every 4th voxel | 0.923 | 0.908 | 0.924 | +0.75 / +0.90 / +0.76 |
| **Block average (standard 9.6 µm level 2)** | 0.937 | 0.929 | 0.939 | **+0.57 / +0.72 / +0.59** |
| Block average + `σ=0.5` post-blur | 0.953 | 0.953 | 0.955 | +0.29 / +0.42 / +0.30 |
| **Block average + `σ=0.6` post-blur** | 0.956 | 0.960 | **0.958** | +0.11 / +0.23 / +0.13 |
| **Block average + `σ=0.7` post-blur** | 0.956 | **0.962** | 0.957 | **−0.00 / +0.08 / +0.01** |
| Gaussian `σ=2.25` fine | 0.960 | 0.964 | 0.964 | +0.19 / +0.31 / +0.21 |
| **Gaussian `σ=2.50` fine** | **0.961** | 0.966 | **0.964** | +0.11 / +0.22 / +0.13 |
| Gaussian `σ=2.75` fine | **0.961** | **0.967** | — | +0.04 / +0.13 / — |

## Conclusions
- **4× block averaging is 3.7–5.3× too sharp** in the fine-detail band compared to real `1.2 m / 113 keV` overview scans (`10^0.57` to `10^0.72`).
- **Best full downscale:** Gaussian blur with `σ ≈ 2.25–2.5` fine voxels (~5.4–6.0 µm) before 4× sampling (`corr 0.949 → 0.970` on `0841`, `0.961–0.966` across 120 surface patches).
- **Isotropic is enough:** Blurring `z` more than `xy` yields negligible gain.
- **Cheap post-blur on existing level-2 pyramids:** `σ ≈ 0.6–0.7` coarse voxels matches the overview fine-detail spectrum closely (`corr 0.956–0.962`).
