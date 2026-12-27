"""Drop-in UFSM fp16/bf16/mxfp8 backend with automatic per-sample old/vctomo DoG selection.

Supports `dog_mode`:
  0 = none (1-ch, no DoG)
  1 = old  (DOG_OLD: [2.981, -3.092, 0.928, 0.153, 0.174])
  2 = vct  (DOG_VCT: [0.474, +0.500, -0.217, +0.553, +0.056])
  3 = auto (per-sample s = std(z - G_0.6) / std(G_0.6 - G_2.5), alpha = clip((s - 0.27) / 0.13, 0, 1),
            blends (1 - alpha) * DOG_OLD + alpha * DOG_VCT cleanly on mixed batches at <0.2 ms overhead)

Backed by `upscaler/libufsm_upscaler_autodog.so` (built via `make autodog`).
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'libufsm_upscaler_autodog.so'
_PREC_MAP = {'auto': 0, 'fp16': 1, 'bf16': 2, 'mxfp8': 3, 'fp32': 4}
_DOG_MODE_MAP = {'none': 0, 'old': 1, 'vct': 2, 'auto': 3, 'aniso': 4}


def resolve_dog_mode(cfg: dict[str, Any]) -> tuple[str, int]:
    if not bool(cfg.get('use_dog', True)):
        return 'none', 0
    dm = str(cfg.get('dog_mode', 'standard'))
    if dm == 'aniso':
        return 'aniso', 4
    if dm == 'auto':
        return 'auto', 3
    if dm == 'vct':
        return 'vct', 2
    if dm == 'old':
        return 'old', 1
    coefs = cfg.get('dog_coefs')
    if coefs is not None and len(coefs) == 5 and abs(float(coefs[0]) - 0.474) < 0.1:
        return 'vct', 2
    return 'old', 1


def _pack_unet_weights(sd: dict[str, torch.Tensor], scale: int) -> np.ndarray:
    parts: list[np.ndarray] = []
    blocks = ['e1', 'e2', 'e3', 'd2', 'd1'] + (['up2'] if scale == 2 else [])
    for blk in blocks:
        for key in (
            f'{blk}.block.0.weight', f'{blk}.block.0.bias',
            f'{blk}.block.1.weight', f'{blk}.block.1.bias',
            f'{blk}.block.3.weight', f'{blk}.block.3.bias',
            f'{blk}.block.4.weight', f'{blk}.block.4.bias',
        ):
            parts.append(sd[key].detach().cpu().float().numpy().ravel())
    parts.append(sd['out.weight'].detach().cpu().float().numpy().ravel())
    parts.append(sd['out.bias'].detach().cpu().float().numpy().ravel())
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


def _load_lib() -> ctypes.CDLL:
    if not _LIB_PATH.exists():
        raise RuntimeError(f'libufsm_upscaler_autodog.so not found at {_LIB_PATH}')
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.ufsm_up_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.ufsm_up_create.restype = ctypes.c_void_p
    lib.ufsm_up_run.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int,
    ]
    lib.ufsm_up_run.restype = ctypes.c_int
    lib.ufsm_up_info.argtypes = [ctypes.c_void_p]
    lib.ufsm_up_info.restype = ctypes.c_char_p
    lib.ufsm_up_destroy.argtypes = [ctypes.c_void_p]
    lib.ufsm_up_destroy.restype = None
    return lib


class UfsmAutoDogUpscaler:
    """Standalone CUDA Tensor-Core 3D UNetUpscaler with per-volume automatic DoG selection."""

    def __init__(self, ckpt_path: str | Path, device: str | int = 'cuda:0', prec: str = 'fp16', dog_mode: str | None = None):
        if prec not in _PREC_MAP:
            raise ValueError(f'Unknown precision {prec!r}')
        dev_idx = int(device.split(':')[1]) if (isinstance(device, str) and ':' in device) else (0 if isinstance(device, str) else int(device))
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        cfg: dict[str, Any] = dict(ckpt['config'])
        if cfg.get('arch', 'unet') != 'unet' or cfg.get('head', 'tri') != 'tri' or cfg.get('res_block', False):
            raise ValueError(f'UfsmAutoDogUpscaler requires plain UNet3DRestorer; got {cfg}')

        self.cfg = cfg
        self.scale = int(cfg.get('scale', 2))
        if dog_mode is not None:
            self.dog_mode_name = dog_mode
            self.dog_mode_id = _DOG_MODE_MAP[dog_mode]
        else:
            self.dog_mode_name, self.dog_mode_id = resolve_dog_mode(cfg)
        self.base_ch = int(cfg['base_ch'])

        flat = _pack_unet_weights(ckpt['state_dict'], self.scale)
        self._lib = _load_lib()
        err = ctypes.create_string_buffer(512)
        self._handle = self._lib.ufsm_up_create(
            dev_idx, _PREC_MAP[prec], int(self.dog_mode_id), self.base_ch, self.scale,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(flat.size), err, 512,
        )
        if not self._handle:
            raise RuntimeError(err.value.decode('utf-8', errors='replace') or 'ufsm_up_create failed')
        self.info = f"{self._lib.ufsm_up_info(self._handle).decode('utf-8', errors='replace')} | dog={self.dog_mode_name}"

    def forward_z(self, z_vol: np.ndarray) -> np.ndarray:
        z_c = np.ascontiguousarray(z_vol, dtype=np.float32)
        d, h, w = z_c.shape
        out = np.empty((d * self.scale, h * self.scale, w * self.scale), dtype=np.float32)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.ufsm_up_run(
            self._handle,
            z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d, h, w,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err, 512,
        )
        if rc != 0:
            raise RuntimeError(err.value.decode('utf-8', errors='replace') or 'ufsm_up_run failed')
        return out

    def close(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.ufsm_up_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class UfsmAutoDogFrozenUp(torch.nn.Module):
    """Drop-in PyTorch wrapper backed by UfsmAutoDogUpscaler with mixed-batch-safe `auto` DoG."""

    def __init__(self, ckpt: str | Path, renorm: bool = True, prec: str = 'fp16', device: int = 0, dog_mode: str | None = None):
        super().__init__()
        self.ufsm = UfsmAutoDogUpscaler(ckpt, device=device, prec=prec, dog_mode=dog_mode)
        self.renorm = bool(renorm)
        self.unfreeze_head = False
        self._pin_in: torch.Tensor | None = None
        self._pin_out: torch.Tensor | None = None

    def _run_net(self, ct: torch.Tensor, return_feat: bool = False, ctx: torch.Tensor | None = None):
        assert not return_feat, 'UfsmAutoDogFrozenUp does not support return_feat'
        with torch.no_grad():
            x = ct.float()
            m = x.mean((2, 3, 4), keepdim=True)
            sd = x.std((2, 3, 4), keepdim=True) + 1e-8
            if ctx is not None:
                p = (ctx.shape[-1] - ct.shape[-1]) // 2
                z_in = (ctx.float() - m) / sd
            else:
                p = 0
                z_in = (x - m) / sd
            B, _, d, h, w = z_in.shape
            sc = self.ufsm.scale
            out_shp = (B, 1, d * sc, h * sc, w * sc)
            use_pin = ct.is_cuda
            if self._pin_in is None or self._pin_in.shape[0] < B or self._pin_in.shape[2:] != (d, h, w):
                self._pin_in = torch.empty((B, 1, d, h, w), dtype=torch.float32, pin_memory=use_pin)
                self._pin_out = torch.empty(out_shp, dtype=torch.float32, pin_memory=use_pin)
            pin_in = self._pin_in[:B]
            pin_out = self._pin_out[:B]
            pin_in.copy_(z_in.detach(), non_blocking=False)
            c_fp = ctypes.POINTER(ctypes.c_float)
            err = ctypes.create_string_buffer(512)
            # Runs per item j -> mixed [old, vctomo] batches get independent alpha_j automatically!
            for j in range(B):
                rc = self.ufsm._lib.ufsm_up_run(
                    self.ufsm._handle,
                    ctypes.cast(pin_in[j, 0].data_ptr(), c_fp),
                    d, h, w,
                    ctypes.cast(pin_out[j, 0].data_ptr(), c_fp),
                    err, 512,
                )
                if rc != 0:
                    raise RuntimeError(err.value.decode('utf-8', errors='replace') or 'ufsm_up_run failed')
            y = pin_out.to(device=ct.device, dtype=torch.float32, non_blocking=False)
            if p > 0:
                p2 = 2 * p
                y = y[:, :, p2:-p2, p2:-p2, p2:-p2]
            if self.renorm:
                ym = y.mean((2, 3, 4), keepdim=True)
                ysd = y.std((2, 3, 4), keepdim=True) + 1e-8
                y = (y - ym) / ysd
            return (y * sd + m).to(ct.dtype)

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        return self._run_net(ct)
