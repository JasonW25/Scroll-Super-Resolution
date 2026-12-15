#!/usr/bin/env python3
"""Seam-free 3D 2x super-resolution & sharpening inference for native ~8.6-9.4 um CT volumes.

Supports:
  - mode='unet'      : 2x super-resolution using UNet3DRestorer (default: weights/r7_lite16.pt, auto ufsm CUDA)
  - mode='dog'       : 1x pure-math 5-term Spatial DoG inverse filter (zero model weights)
  - mode='trilinear' : 2x trilinear interpolation baseline
  - Crop + context halo mode (`upscale_crop`): e.g. 68^3 native -> 136^3 -> central 128^3
  - Volume sliding-window mode (`upscale_volume`): 3D Hann-windowed overlap-add for .npy/.npz/.tif/.zarr

Examples:
  # Upscale a 3D .npy or .tif volume with default weights/r7_lite16.pt (auto ufsm if built)
  python upscale.py --input chunk.npy --output chunk_2x.npy

  # Upscale a Zarr sub-volume (z0:z1,y0:y1,x0:x1) to uint8 TIFF using r10_v3_surfanom.pt
  python upscale.py --input scroll.zarr --roi 1000:1128,2000:2128,2000:2128 \\
    --ckpt weights/r10_v3_surfanom.pt --out-dtype uint8 --output chunk_2x.tif

  # Output 2 channels [trilinear_zscore, upscaled_zscore] for downstream models
  python upscale.py --input chunk.npy --two-channel --output chunk_2ch.npy
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from upscaler import UfsmUpscaler, build_input, dog_sharpen, load_upscaler, try_create_ufsm

HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = HERE / 'weights/r7_lite16.pt'


def _hann_window_3d(tile: int, device: torch.device | str) -> torch.Tensor:
    w = torch.hann_window(tile, periodic=False, device=device).clamp(min=1e-3)
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


@torch.no_grad()
def upscale_crop(
    ct_crop: np.ndarray | torch.Tensor,
    model: torch.nn.Module | UfsmUpscaler,
    use_dog: bool = True,
    ctx_crop: np.ndarray | torch.Tensor | None = None,
    stats_mask_nonzero: bool = False,
    device: str | torch.device | None = None,
) -> np.ndarray | torch.Tensor:
    """Upscale a single 3D native crop with optional surrounding real-CT context halo.

    When `ctx_crop` is provided (e.g., shape (68, 68, 68) around a (64, 64, 64) `ct_crop`),
    mean/std are computed strictly from `ct_crop`, applied to `ctx_crop`, upscaled 2x (136^3),
    and center-cropped back to (128, 128, 128) to eliminate G_5.0 DoG replicate-pad edge effects.
    """
    is_np = not torch.is_tensor(ct_crop)
    if isinstance(model, UfsmUpscaler):
        x_np = ct_crop.detach().cpu().numpy().astype(np.float32) if not is_np else np.asarray(ct_crop, dtype=np.float32)
        if stats_mask_nonzero and (x_np > 0).sum() > 1000:
            fg = x_np[x_np > 0]
            mu, sd = float(fg.mean()), float(max(fg.std(), 1e-6))
        else:
            mu, sd = float(x_np.mean()), float(max(x_np.std(), 1e-6))
        if ctx_crop is not None:
            xc_np = ctx_crop.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(ctx_crop) else np.asarray(ctx_crop, dtype=np.float32)
            pad = (xc_np.shape[-1] - x_np.shape[-1]) // 2
            z_in = (xc_np - mu) / sd
        else:
            pad = 0
            z_in = (x_np - mu) / sd
        y_np = model.forward_z(z_in)
        if pad > 0:
            p2 = 2 * pad
            y_np = y_np[p2:-p2, p2:-p2, p2:-p2]
        out_np = (y_np * sd + mu).astype(np.float32)
        return out_np if is_np else torch.from_numpy(out_np).to(ct_crop.device)

    if device is None:
        device = next(model.parameters()).device

    x = torch.as_tensor(ct_crop, dtype=torch.float32, device=device)
    if stats_mask_nonzero and (x > 0).sum() > 1000:
        fg = x[x > 0]
        mu, sd = fg.mean(), fg.std().clamp(min=1e-6)
    else:
        mu, sd = x.mean(), x.std().clamp(min=1e-6)

    if ctx_crop is not None:
        xc = torch.as_tensor(ctx_crop, dtype=torch.float32, device=device)
        pad = (xc.shape[-1] - x.shape[-1]) // 2
        z_in = (xc - mu) / sd
    else:
        pad = 0
        z_in = (x - mu) / sd

    inp = build_input(z_in, use_dog=use_dog)[None]
    use_amp = torch.device(device).type == 'cuda'
    with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
        y = model(inp)[0, 0].float()

    if pad > 0:
        p2 = 2 * pad
        y = y[p2:-p2, p2:-p2, p2:-p2]
    out = y * sd + mu
    return out.cpu().numpy().astype(np.float32) if is_np else out


@torch.no_grad()
def upscale_volume(
    vol_np: np.ndarray,
    ckpt_path: str | Path | None = DEFAULT_CKPT,
    mode: str = 'unet',
    tile: int = 96,
    overlap: int = 24,
    preserve_scale: bool = True,
    two_channel: bool = False,
    out_dtype: str = 'float32',
    compile_model: bool = False,
    backend: str = 'auto',
    ufsm_prec: str = 'auto',
    device: str | None = None,
    quiet: bool = False,
) -> np.ndarray:
    """Restore (1x DoG) or 2x-upscale a 3D numpy volume (D, H, W) using 3D Hann overlap-add."""
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    dev = torch.device(device)

    vol_f = np.asarray(vol_np, dtype=np.float32)
    fg = vol_f[vol_f > 0] if (vol_f > 0).sum() > 1000 else vol_f
    mu = float(fg.mean())
    sd = float(max(fg.std(), 1e-6))
    vz_np = (vol_f - mu) / sd

    d, h, w = vz_np.shape
    if mode == 'trilinear':
        t0 = time.time()
        tri = F.interpolate(
            torch.from_numpy(vz_np)[None, None],
            scale_factor=2,
            mode='trilinear',
            align_corners=False,
        )[0, 0].numpy()
        if two_channel:
            return np.stack([tri, tri], axis=0).astype(np.float32)
        out = (tri * sd + mu) if preserve_scale else tri
        if not quiet:
            print(f'[trilinear] {vol_f.shape} -> {out.shape} in {time.time() - t0:.2f}s', flush=True)
        return _cast_dtype(out, out_dtype)

    scale = 1
    model, use_dog = None, True
    ufsm_runner: UfsmUpscaler | None = None
    if mode == 'unet':
        if not ckpt_path:
            raise ValueError('ckpt_path is required when mode="unet"')
        if backend not in ('auto', 'ufsm', 'torch'):
            raise ValueError(f'Unknown backend {backend!r}; choose from auto, ufsm, torch')
        if backend == 'ufsm':
            ufsm_runner = UfsmUpscaler(ckpt_path, device=device, prec=ufsm_prec)
        elif backend == 'auto' and dev.type == 'cuda' and (tile & 3) == 0:
            ufsm_runner = try_create_ufsm(ckpt_path, device=dev, prec=ufsm_prec)
        if ufsm_runner is not None:
            scale = ufsm_runner.scale
            use_dog = ufsm_runner.use_dog
            if not quiet:
                print(f'[ufsm] {ufsm_runner.info}', flush=True)
        else:
            model, cfg = load_upscaler(ckpt_path, device=dev, compile_model=compile_model and dev.type == 'cuda')
            scale = int(cfg.get('scale', 2))
            use_dog = bool(cfg.get('use_dog', True))
            if not quiet:
                print(f'[torch] {Path(ckpt_path).name} on {dev}', flush=True)

    pad_d = max(0, tile - d)
    pad_h = max(0, tile - h)
    pad_w = max(0, tile - w)
    if pad_d or pad_h or pad_w:
        vz_pad = np.pad(vz_np, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='reflect')
    else:
        vz_pad = vz_np

    dp, hp, wp = vz_pad.shape
    out_acc = np.zeros((dp * scale, hp * scale, wp * scale), dtype=np.float32)
    w_acc = np.zeros((dp * scale, hp * scale, wp * scale), dtype=np.float32)
    win = _hann_window_3d(tile * scale, device='cpu').numpy()

    stride = tile - overlap
    if stride <= 0:
        raise ValueError(f'overlap ({overlap}) must be smaller than tile ({tile})')
    zs = _tile_starts(dp, tile, stride)
    ys = _tile_starts(hp, tile, stride)
    xs = _tile_starts(wp, tile, stride)
    total_tiles = len(zs) * len(ys) * len(xs)
    done_tiles = 0
    t0 = time.time()
    use_amp = dev.type == 'cuda'

    try:
        for z0 in zs:
            for y0 in ys:
                for x0 in xs:
                    tile_np = vz_pad[z0:z0 + tile, y0:y0 + tile, x0:x0 + tile]
                    if mode == 'unet' and ufsm_runner is not None:
                        pred_np = ufsm_runner.forward_z(tile_np)
                    else:
                        patch = torch.from_numpy(tile_np).to(dev)
                        if mode == 'dog':
                            pred = dog_sharpen(patch, normalize=False)
                        else:
                            inp = build_input(patch, use_dog=use_dog)[None]
                            with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
                                pred = model(inp)[0, 0].float()
                        pred_np = pred.cpu().numpy()
                    oz, oy, ox = z0 * scale, y0 * scale, x0 * scale
                    ot = tile * scale
                    out_acc[oz:oz + ot, oy:oy + ot, ox:ox + ot] += pred_np * win
                    w_acc[oz:oz + ot, oy:oy + ot, ox:ox + ot] += win
                    done_tiles += 1
                    if not quiet and (done_tiles == total_tiles or done_tiles % max(1, total_tiles // 5) == 0):
                        dt = max(time.time() - t0, 1e-6)
                        mvox = (done_tiles * (tile ** 3)) / 1e6 / dt
                        print(f'  [{mode}] tile {done_tiles}/{total_tiles} ({mvox:.2f} in-MVox/s)', flush=True)
    finally:
        if ufsm_runner is not None:
            ufsm_runner.close()

    restored_z = (out_acc / np.maximum(w_acc, 1e-6))[:d * scale, :h * scale, :w * scale]
    restored_z = (restored_z - restored_z.mean()) / max(float(restored_z.std()), 1e-6)

    if two_channel:
        if scale == 1:
            raw_z = vz_np
        else:
            raw_z = F.interpolate(
                torch.from_numpy(vz_np)[None, None],
                scale_factor=scale,
                mode='trilinear',
                align_corners=False,
            )[0, 0].numpy()
        return np.stack([raw_z, restored_z], axis=0).astype(np.float32)

    out = (restored_z * sd + mu) if preserve_scale else restored_z
    return _cast_dtype(out, out_dtype)


def _cast_dtype(arr: np.ndarray, out_dtype: str) -> np.ndarray:
    if out_dtype == 'uint8':
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if out_dtype == 'uint16':
        return np.clip(np.rint(arr), 0, 65535).astype(np.uint16)
    if out_dtype == 'float16':
        return arr.astype(np.float16)
    return arr.astype(np.float32)


def _parse_roi(roi_str: str) -> tuple[slice, slice, slice]:
    parts = roi_str.split(',')
    if len(parts) != 3:
        raise ValueError(f'Expected z0:z1,y0:y1,x0:x1, got: {roi_str}')
    slices = []
    for p in parts:
        a, b = p.split(':')
        slices.append(slice(int(a), int(b)))
    return tuple(slices)  # type: ignore[return-value]


def _read_volume(path: str, roi: str | None) -> np.ndarray:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == '.npz':
        d = np.load(p)
        vol = d['coarse'] if 'coarse' in d else d[d.files[0]]
    elif suf == '.npy':
        vol = np.load(p, mmap_mode='r' if roi else None)
    elif suf in ('.tif', '.tiff'):
        import tifffile
        vol = tifffile.imread(p)
    elif suf == '.zarr' or p.is_dir():
        import zarr
        z = zarr.open(str(p), mode='r')
        if isinstance(z, zarr.Group):
            z = z['0'] if '0' in z else next(iter(z.arrays()))[1]
        if roi is None:
            return np.asarray(z[:])
        sl = _parse_roi(roi)
        return np.asarray(z[sl])
    else:
        raise ValueError(f'Unsupported input format: {path}')
    return np.asarray(vol[_parse_roi(roi)] if roi else vol)


def _write_volume(path: str, arr: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suf = p.suffix.lower()
    if suf in ('.tif', '.tiff'):
        import tifffile
        tifffile.imwrite(p, arr)
    elif suf == '.zarr':
        import zarr
        z = zarr.open(str(p), mode='w', shape=arr.shape, chunks=(128, 128, 128), dtype=arr.dtype)
        z[:] = arr
    else:
        np.save(p, arr)


def main() -> None:
    ap = argparse.ArgumentParser(description='2x 3D CT super-resolution & DoG sharpening')
    ap.add_argument('--input', required=True, help='Input .npy, .npz, .tif/.tiff, or .zarr')
    ap.add_argument('--output', required=True, help='Output .npy, .tif/.tiff, or .zarr')
    ap.add_argument('--roi', default=None, help='Optional sub-box z0:z1,y0:y1,x0:x1')
    ap.add_argument('--mode', choices=['unet', 'dog', 'trilinear'], default='unet')
    ap.add_argument('--ckpt', default=str(DEFAULT_CKPT), help='Checkpoint path for --mode unet')
    ap.add_argument('--tile', type=int, default=96, help='Input tile size (default 96 -> 192^3 output)')
    ap.add_argument('--overlap', type=int, default=24, help='Tile overlap in input voxels')
    ap.add_argument('--two-channel', action='store_true', help='Save [trilinear_z, upscaled_z] float32')
    ap.add_argument('--out-dtype', choices=['float32', 'float16', 'uint8', 'uint16'], default='float32')
    ap.add_argument('--compile', action='store_true', help='Use torch.compile on CUDA (torch backend)')
    ap.add_argument('--backend', choices=['auto', 'ufsm', 'torch'], default='auto',
                    help='Inference backend (auto uses ufsm if built & compatible, else torch)')
    ap.add_argument('--ufsm-prec', choices=['auto', 'fp16', 'bf16', 'mxfp8', 'fp32'], default='auto',
                    help='Precision for --backend ufsm (mxfp8 requires RTX 50-series sm_120a)')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    vol = _read_volume(args.input, args.roi)
    if not args.quiet:
        print(f'Loaded {args.input}: shape={vol.shape}, dtype={vol.dtype}', flush=True)

    out = upscale_volume(
        vol,
        ckpt_path=args.ckpt,
        mode=args.mode,
        tile=args.tile,
        overlap=args.overlap,
        two_channel=args.two_channel,
        out_dtype=args.out_dtype,
        compile_model=args.compile,
        backend=args.backend,
        ufsm_prec=args.ufsm_prec,
        device=args.device,
        quiet=args.quiet,
    )
    _write_volume(args.output, out)
    if not args.quiet:
        print(f'Saved {out.shape} ({out.dtype}) -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
