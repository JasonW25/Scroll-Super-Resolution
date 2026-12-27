# `vctomo` 2× 3D CT Upscaler & Auto-DoG Hybrid

A fast, drop-in 2× 3D CT upscaler (`UNet3DRestorer`, `16ch` / `32ch`) trained for both **legacy ~9 µm scans** and **new `vctomo` (8.6–9.4 µm) scans**, with automatic per-volume DoG preprocessing that works on pure or **mixed batches** at **zero speed overhead** over the standard `lite16` `UFSM` CUDA backend.

---

## 1. Why `vctomo` Needed a New Upscaler & Preprocessing

Auditing paired coarse (`~9 µm`) vs. registered fine (`2.4 µm` → `4.5 µm` target) volumes across `0139`, `0814`, `0009B`, and `1203` revealed three major physical differences between legacy scans and `vctomo`:

1. **`2.4–2.8×` higher high-frequency SNR on `vctomo`:**
   - At `k = 0.359 / 0.422 / 0.453` cycles/native-voxel: `vctomo` FSC = **`0.796 / 0.652 / 0.553`** (SNR `3.91 / 1.87 / 1.24`) vs. legacy **`0.615 / 0.415 / 0.311`** (SNR `1.60 / 0.71 / 0.45`).
   - `vctomo` is also sharper in-plane (`XY` FSC `0.88–0.94`) than along `Z` (`0.76–0.88`).
2. **The legacy 5-term DoG (`DOG_OLD`) is backwards on `vctomo`:**
   - Legacy scans needed strong high-frequency boosting (`DOG_OLD = [2.981, -3.092, 0.928, 0.153, 0.174]`, lifting 1× correlation `0.9184 → 0.9268`).
   - `vctomo` (`pag1000`) is already high-frequency boosted (`W_opt = 0.77–0.84` across `k = 0.11–0.48`, `0.40` at Nyquist) and under-weighted at low frequencies (`W_opt = 1.33`). Applying `DOG_OLD` to `vctomo` **drops** 1× correlation from **`0.9348 → 0.8971`** (papyrus `0.8271 → 0.7551`).
   - Fitting the 5-term DoG on `vctomo` (**`DOG_VCT = [0.474, +0.500, -0.217, +0.553, +0.056]`**, same sigmas `(0.6, 1.2, 2.5, 5.0)`) lifts `vctomo` 1× correlation to **`0.9525`** (papyrus **`0.8564`**, **`+0.1013`** over `DOG_OLD`).
3. **Continuous sharpness spectrum across scrolls:**
   - Legacy scans (`0841`, `0846A`), softer `8.64 µm` `vctomo` scans (`0343`, `0306B`), and sharp `vctomo` scans (`0009B`, `0814`, `0211`, `0139`) form a smooth spectrum rather than a hard binary split.

---

## 2. Automatic Per-Volume DoG (`DOG_AUTO`, Mixed-Batch Safe)

Instead of passing manual scan-type flags, **`DOG_AUTO`** measures each input cube's spatial sharpness ratio directly from the Gaussian blurs already computed for DoG (zero FFTs, `< 0.1 ms`):

$$s = \frac{\operatorname{std}(z - G_{0.6}(z))}{\operatorname{std}(G_{0.6}(z) - G_{2.5}(z))}, \qquad \alpha = \operatorname{clip}\!\left(\frac{s - 0.27}{0.13},\, 0,\, 1\right)$$

$$\operatorname{DOG}_{\text{auto}}(z) = (1 - \alpha)\,\operatorname{DOG}_{\text{OLD}}(z) + \alpha\,\operatorname{DOG}_{\text{VCT}}(z)$$

- **Legacy scans (`0841`, `0846A`):** `s ≈ 0.26–0.29` → `α ≈ 0.0–0.15` (routes to `DOG_OLD`).
- **Soft `8.64 µm` `vctomo` (`0343`, `0306B`):** `s ≈ 0.31–0.34` → `α ≈ 0.27–0.55` (smooth intermediate blend).
- **Sharp `vctomo` (`0009B`, `0814`, `0211`, `0139`):** `s ≈ 0.37–0.44` → `α ≈ 0.77–1.00` (routes to `DOG_VCT`).
- **Mixed-batch safe:** `s` and `α` are computed independently per batch element (`dim=(1,2,3,4)` in PyTorch, per-volume inside the CUDA backend), so legacy and `vctomo` cubes can be freely mixed in the same batch with zero cross-sample leakage.

---

## 3. Training Recipe

### Architecture
- **Deployment network:** Plain `UNet3DRestorer` (`in_ch=2`: `[z, DOG_auto(z)]`, `scale=2`, `head='tri'`, `base_ch=16` for `lite16` or `32` for `lite32`).
- **Training-time reparameterization:** Multi-branch RepVGG-style 3×3×3 + 1×1×1 + identity blocks + EMA (`0.999`), folded algebraically into a standard single-conv `UNet3DRestorer` at save time (`max|folded - raw| ≈ 2e-6`, zero inference overhead).

### Loss & Data Recipe
- **Paired training data (100% 3D Ink / Grand Prize compliant — zero Grand Prize scrolls used at any Z):**
  - `vctomo`: `PHerc0139`, `PHerc0814`, `PHerc0009B`, `PHerc1203` (`pairs_sr2x_g057_vctomo`, `σ_target = 0.57`).
  - Legacy (for hybrid): `PHerc0139`, `PHerc0814`, `PHerc0841`, `PHerc0009B` (`pairs_sr2x_g057_v3`, 50/50 mixed batches).
  - *No Grand Prize scrolls (`Scroll 1 / Paris 4`, `Scroll 2 / Paris 3`, `Scroll 3 / 0332`, `Scroll 4 / 1667`, `Scroll 5 / 0172`) were used anywhere in training or teacher distillation.*
- **Loss function (`grad1 + band35`):**
  - `L1` voxel loss + `1.0 × 3D gradient L1` (`grad_w=1.0`) + **`0.35 × high-frequency band L1`** (`band_w=0.35`, computed on `G_1.0(x) - G_2.2(x)` to prevent MMSE high-frequency power collapse without hallucinating noise).
- **Teacher distillation (`lite16` models):**
  - `50%` ground-truth target + `50%` teacher target (`vct_c32_dogauto_band35_clean.pt` on `vctomo`, `r7_clean.pt` on legacy for the hybrid).
- **Schedule:** `16,000` steps, `batch=4`, `crop=48` (`96³` fine), `AdamW` `lr=3e-4` with cosine decay, `bf16` autocast, 3D flips + 90° `XY` rotations.

### What Did Not Work (Ruled Out)
- **Surface-anomaly loss (`surf_anom_w > 0`):** Consistently degraded soft `8.64 µm` `vctomo` (`PHerc0343`) across 3/3 runs.
- **Synthetic Gaussian blur augmentation (`blur_p > 0` / `bridge_p > 0`):** Consistently hurt `PHerc0343` and `PHerc0211` across 5/5 controlled runs.
- **Heavy HF forcing (`band_w = 1.2` on `G_0.7`):** Caused high-frequency hallucination (`pow_hi = 1.106`, `fsc_hi` collapsed to `0.0782`).
- **Pure L1 without HF band loss (`band_w = 0`):** Collapsed `pow_hi` (`0.0644` vs `0.0887`), losing `-0.0051` on `VCT6` downstream AUC.

### Training Commands

**1. `32ch` `vctomo` Teacher (`vct_c32_dogauto_band35_clean.pt`):**
```bash
python train_vctomo_upscaler.py \
  --out vct_c32_dogauto_band35_clean.pt \
  --base_ch 32 --dog_mode auto --steps 10000 --batch 4 --crop 48 \
  --lr 3e-4 --grad_w 1.0 --band_w 0.35 --surf_anom_w 0.0 --blur_p 0.0 --old_mix 0.0
```

**2. Fast `16ch` `vctomo`-Only (`vct_c16_dogauto_band35_clean.pt`):**
```bash
python train_vctomo_upscaler.py \
  --out vct_c16_dogauto_band35_clean.pt \
  --base_ch 16 --dog_mode auto --steps 16000 --batch 4 --crop 48 \
  --lr 3e-4 --grad_w 1.0 --band_w 0.35 --surf_anom_w 0.0 --blur_p 0.0 --old_mix 0.0 \
  --teacher vct_c32_dogauto_band35_clean.pt --teacher_w 0.5
```

**3. Fast `16ch` Auto-DoG Hybrid (`v3_lite16_hybrid_autodog_clean.pt`):**
```bash
python train_hybrid_autodog.py \
  --out v3_lite16_hybrid_autodog_clean.pt \
  --base_ch 16 --steps 16000 --batch 4 --crop 48 \
  --lr 3e-4 --grad_w 1.0 --band_w 0.35 --bridge_p 0.0 \
  --teacher_vct vct_c32_dogauto_band35_clean.pt \
  --teacher_old r7_clean.pt --teacher_w 0.5
```

---

## 4. Reconstruction Fidelity & Downstream Eval (`model1` vs `model2`)

### 91-Patch Held-Out Reconstruction Metrics

| Checkpoint | Width / DoG | `vctomo` `r_all` | `vctomo` `fsc_hi` | `vctomo` `pow_hi` | Legacy `fsc_hi` |
|---|---|---:|---:|---:|---:|
| `trilinear` (2×) | — | `0.9250` | `0.0360` | `0.0860` | — |
| `v2e_hyb` (previous hybrid) | `16ch` `DOG_OLD` | `0.9437` | `0.1673` | `0.0674` | `0.1379` |
| `v2e_vct` (previous `vctomo`) | `16ch` `DOG_OLD` | `0.9436` | `0.1705` | `0.0628` | — |
| **`vct_c32_dogauto_band35_clean`** | `32ch` `DOG_AUTO` | **`0.9440`** | **`0.1817`** | **`0.0894`** | — |
| **`vct_c16_dogauto_band35_clean`** | `16ch` `DOG_AUTO` (`vctomo`-only) | `0.9435` | `0.1767` | `0.0837` | — |
| **`v3_lite16_hybrid_autodog_clean`** | `16ch` `DOG_AUTO` (hybrid) | `0.9430` | `0.1722` | `0.0887` | **`0.1416`** |

### Downstream Eval Comparison (`model1` vs `model2`, Step 2000)

`model1` was trained with the previous hybrid upscaler (`v2e_hyb`); `model2` was trained identically with the new `v3_lite16_hybrid_autodog_clean` upscaler.

| Metric | `model1` (step 1000) | `model2` (step 1000) | `model1` (step 2000) | `model2` (step 2000) | Δ at Step 2000 |
|---|---:|---:|---:|---:|---:|
| **All-8 Macro AUC** | `0.7697` | `0.7726` | `0.7966` | **`0.8048`** | **`+0.0082`** |
| **VCT-6 Macro AUC** | `0.7947` | `0.8002` | `0.8223` | **`0.8340`** | **`+0.0117`** |
| Core-4 AUC | `0.7958` | `0.8000` | `0.8153` | **`0.8205`** | **`+0.0052`** |
| Unseen-4 AUC | `0.7436` | `0.7452` | `0.7778` | **`0.7892`** | **`+0.0114`** |
| Min-Scroll AUC | `0.6347` | `0.6312` | `0.6540` | **`0.6585`** | **`+0.0045`** |
| Crop AUC | `0.6257` | `0.6314` | `0.6195` | **`0.6231`** | **`+0.0036`** |
| Oblique AUC | `0.7278` | `0.7317` | `0.7609` | **`0.7717`** | **`+0.0108`** |
| Judge0139 AUC | `0.6820` | `0.6869` | `0.7164` | **`0.7230`** | **`+0.0066`** |

#### Per-Scroll AUC (Step 2000)

| Scroll | `model1` | `model2` | Δ |
|---|---:|---:|---:|
| `PHerc0814-9um` | `0.7583` | **`0.7609`** | `+0.0026` |
| `PHerc0009B-8um` | `0.8419` | **`0.8507`** | `+0.0088` |
| `PHerc0139-9um` | `0.8765` | **`0.8940`** | `+0.0175` |
| `PHerc0306B` | `0.9131` | **`0.9272`** | `+0.0141` |
| `PHerc0343` | `0.8039` | **`0.8353`** | **`+0.0314`** |
| `PHerc0211` | `0.7402` | `0.7356` | `-0.0046` |
| `PHerc0841-9um` | `0.7846` | `0.7765` | `-0.0081` |
| `PHerc0846A` | `0.6540` | **`0.6585`** | `+0.0045` |
| `judge0139` | `0.7164` | **`0.7230`** | `+0.0066` |

---

## 5. Fast `UFSM-AutoDoG` CUDA Backend & Usage

Build both CUDA backends (including `upscaler/libufsm_upscaler_autodog.so`):
```bash
make autodog   # or `make all`
```

The standalone CUDA backend (`csrc/ufsm_upscaler_autodog.cu` → `upscaler/libufsm_upscaler_autodog.so`, wrapped by `upscaler/ufsm_autodog.py`) computes `s` and `α` directly from the existing `G_0.6` and `G_2.5` blur passes with **zero extra blurs and zero latency overhead**.

### Latency (`fp16`)

| Backend / Config | GPU | `68³ → 136³` | `96³ → 192³` | `128³ → 256³` |
|---|---|---:|---:|---:|
| Original `ufsm` (`lite16`, fixed `DOG_OLD`) | RTX 5060 Ti | `6.91 ms` | `16.23 ms` | `40.70 ms` |
| **`UFSM-AutoDoG` (`lite16`, `DOG_AUTO`)** | **RTX 5060 Ti** | **`6.77 ms`** | **`16.12 ms`** | **`40.94 ms`** |
| `UFSM-AutoDoG` (`lite32`, `DOG_AUTO`) | RTX 5060 Ti | `19.64 ms` | `46.41 ms` | `112.62 ms` |
| `UFSM-AutoDoG` (`lite16`, `DOG_AUTO`) | RTX 3060 | `13.48 ms` | `32.86 ms` | `78.40 ms` |

### Mixed-Batch Parity
Tested on a single `B=4` mixed batch containing `[PHerc0841-9um (legacy), PHerc0139-9um (sharp vctomo), PHerc0846A (legacy), PHerc0343 (soft vctomo)]`:
- Independent per-item routing: `α = [0.0833, 1.0000, 0.0000, 0.2690]`
- Correlation vs. PyTorch reference: **`0.999999`** on all 4 items
- Correlation vs. single-item `B=1` inference: **`1.00000000`** on all 4 items (order-invariant, zero cross-batch leakage)

### Python Drop-In Usage
```python
from upscaler.ufsm_autodog import UfsmAutoDogFrozenUp

# Default (recommended): automatic per-volume routing (safe for mixed batches)
up = UfsmAutoDogFrozenUp(
    'weights/v3_lite16_hybrid_autodog_clean.pt',   # or 'weights/vct_c16_dogauto_band35_clean.pt'
    renorm=True,
    prec='fp16',
    device=0,
    dog_mode='auto',   # 'auto' (default) | 'vct' (force vctomo) | 'old' (force legacy) | 'none'
)

# Works identically on legacy, vctomo, or mixed batches:
# ct_64: (B, 1, 64, 64, 64), ctx_68: (B, 1, 68, 68, 68)
out_128 = up._run_net(ct_64, ctx=ctx_68)
```

For single-scroll inference where the scan type is known in advance, pass `dog_mode='vct'` (for `vctomo` scans) or `dog_mode='old'` (for legacy scans) to override auto-detection.

### Auto-Detection Accuracy (`1,727` Real `68³` Crops Across 8 Scrolls)
- **Overall legacy vs. `vctomo` ROC AUC:** **`0.9893`** (`94.90%` binary accuracy at `s = 0.309`; `98.1%` excluding soft `PHerc0343`).
- `100.0%` separation on `PHerc0841-9um` (legacy), `PHerc0814-9um`, `PHerc0139-9um`, and `PHerc0211` (`vctomo`); `93.0%` on `PHerc0846A`; `96.1%–96.2%` on `PHerc0009B` and `PHerc0306B`.
- Soft `8.64 µm` `PHerc0343` sits physically between legacy and sharp `vctomo` (`s_med = 0.304 → α_med = 0.26`), so the continuous blend smoothly assigns an intermediate filter rather than hard-switching.
