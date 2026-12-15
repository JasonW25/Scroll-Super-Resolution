# Sharpening & Upscaling Native ~9 µm CT Scans Toward 2.4 µm Detail

*Research summary — 2026-12-05.*

## 1. Goal & Motivation
In [`01_downscaling_psf_study.md`](01_downscaling_psf_study.md), we calibrated how `2.4 µm` scans degrade into native `8.6–9.4 µm / 113 keV / 1.2 m` overview scans. Here we invert the problem: **recovering true `2.4 µm`-like sharpness and sub-Nyquist papyrus detail from native `8–9 µm` scans**.

All initial 1×/2× benchmarks are strictly Leave-One-Scroll-Out (LOSO) across the 3 paired ESRF scrolls (`PHerc0139`, `0814`, `0841`, 40 surface-centered patches each = 120 patches).

---

## 2. Why Naive Sharpening & Gaussian Deconvolution Fail

Computing the **Fourier Shell Correlation (FSC)** and optimal radial Wiener transfer gain `W_opt` between native `9.4 µm` and ground-truth `2.4 µm` `box4` reveals two physical facts:

| Freq (cy/vx) | FSC (`0139 / 0814 / 0841`) | Optimal `W_opt` | Amp ratio (`box4 / native`) | Est. SNR |
| :---: | :---: | :---: | :---: | :---: |
| 0.016 | 0.996 / 0.986 / 0.996 | **1.12** | 1.13 | 66.6 |
| 0.078 | 0.989 / 0.988 / 0.990 | **0.90** | 0.91 | 44.7 |
| **0.141** | 0.971 / 0.972 / 0.975 | **0.84** *(dip)* | 0.86 | 17.3 |
| 0.203 | 0.937 / 0.928 / 0.937 | **0.92** | 0.98 | 6.8 |
| 0.266 | 0.881 / 0.843 / 0.866 | **1.16** | 1.32 | 2.9 |
| **0.359** | 0.729 / 0.622 / 0.667 | **1.41** *(boost)* | 2.11 | 0.83 |
| 0.422 | 0.605 / 0.495 / 0.522 | **1.22** | 2.29 | 0.41 |
| 0.484 | 0.416 / 0.355 / 0.345 | **0.96** *(roll-off)* | 2.63 | 0.16 |

1. **1.2 m phase-contrast overshoot in the mid-band (`0.08–0.18` cy/vx):** At papyrus sheet/gap wavelengths (~5–12 coarse voxels), the `1.2 m` overview scan has *excess* relative amplitude (`W_opt = 0.84–0.90`). Standard unsharp masking, Laplacian sharpening, Gaussian Wiener/Tikhonov, and Richardson-Lucy amplify this halo too, **lowering** correlation (`0.941 → 0.935–0.939`).
2. **Usable signal survives up to `~0.40` cy/vx (`FSC = 0.60–0.88`):** Dipping `0.08–0.18` cy/vx while boosting `0.25–0.40` cy/vx and rolling off above `0.45` recovers real papyrus structure.

---

## 3. 120-Patch LOSO Benchmark (1× Restoration to `box4`)

| Method | `r_all` (`0139 / 0814 / 0841`) | `r_pap` *(papyrus)* | `r_hi` *(>0.20)* | `grad_r` *(edges)* | `fsc_hi` *(0.25–0.45)* | `logHi` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw native `9.4 µm`** | 0.9323 (0.935 / 0.926 / 0.936) | 0.7743 | 0.7620 | 0.7967 | 0.6454 | −0.719 |
| **5-term Spatial DoG (LOSO)** | **0.9398** (0.941 / 0.935 / 0.943) | **0.7948** | 0.7764 | 0.8240 | 0.6707 | −0.452 |
| Radial Wiener (LOSO) | 0.9396 (0.941 / 0.934 / 0.944) | 0.7927 | 0.7757 | 0.8190 | 0.6637 | −0.609 |
| Cylindrical `(k_z, k_xy)` Wiener | 0.9397 (0.941 / 0.936 / 0.943) | 0.7950 | 0.7798 | 0.8234 | 0.6722 | −0.541 |
| Tiny 3D ResCNN (~140k, LOSO) | 0.9409 (0.943 / 0.933 / 0.946) | 0.7940 | 0.7867 | 0.8321 | 0.6863 | −0.465 |
| **Compact 3D U-Net (~880k, LOSO)** | **0.9451** (0.947 / 0.939 / 0.949) | **0.8000** | **0.8002** | **0.8464** | **0.7049** | −0.447 |

### Pure-Math 5-Term Drop-In Filter (`dog_sharpen`)
A 5-term separable 3D Difference-of-Gaussians filter matches full 3D FFT Wiener with zero FFT and zero learned weights:

$$\hat{x} = 2.981\,y - 3.092\,G_{0.6}(y) + 0.928\,G_{1.2}(y) + 0.153\,G_{2.5}(y) + 0.174\,G_{5.0}(y)$$

Implemented in `upscaler/model.py:dog_sharpen()` and fed as the second input channel `[z, DoG(z)]` into `UNet3DRestorer`.

---

## 4. Extension to True 2× Super-Resolution (`~9.4 µm → ~4.7 µm`)
Because `UNet3DRestorer` breaks the linear FSC ceiling (`+0.084` FSC at `0.391` cy/vx), extending the output to a `2×` subgrid (`prepare_pairs.py`, `train.py`) enables genuine sub-Nyquist recovery beyond `0.5` coarse cy/vx (`>0.25` fine `2×` cy/vx), which subsequent experiments (`03_upscaler_experiments_and_ablations.md`) optimize and validate on downstream 3D ink detection.
