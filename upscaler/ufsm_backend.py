"""Optional C23/CUDA Tensor-Core backend adapted from SuperOptimizer/ufsm (MIT)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LIB_PATH = Path(__file__).resolve().parent / 'libufsm_upscaler.so'

_PREC_MAP = {
    'auto': 0,
    'fp16': 1,
    'bf16': 2,
    'mxfp8': 3,
    'fp32': 4,
}


def _load_lib() -> ctypes.CDLL:
    if not _LIB_PATH.exists():
        raise RuntimeError(
            f'UFSM CUDA backend library not found at {_LIB_PATH}. '
            'Build it first by running `make` in the repository root.'
        )
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.ufsm_up_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.ufsm_up_create.restype = ctypes.c_void_p
    lib.ufsm_up_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.ufsm_up_run.restype = ctypes.c_int
    lib.ufsm_up_info.argtypes = [ctypes.c_void_p]
    lib.ufsm_up_info.restype = ctypes.c_char_p
    lib.ufsm_up_destroy.argtypes = [ctypes.c_void_p]
    lib.ufsm_up_destroy.restype = None
    return lib


def _pack_unet_weights(sd: dict[str, torch.Tensor], scale: int) -> np.ndarray:
    """Pack UNet3DRestorer state_dict in the exact order expected by ufsm_up_create."""
    parts: list[np.ndarray] = []
    blocks = ['e1', 'e2', 'e3', 'd2', 'd1'] + (['up2'] if scale == 2 else [])
    for blk in blocks:
        for key in (
            f'{blk}.block.0.weight',
            f'{blk}.block.0.bias',
            f'{blk}.block.1.weight',
            f'{blk}.block.1.bias',
            f'{blk}.block.3.weight',
            f'{blk}.block.3.bias',
            f'{blk}.block.4.weight',
            f'{blk}.block.4.bias',
        ):
            parts.append(sd[key].detach().cpu().float().numpy().ravel())
    parts.append(sd['out.weight'].detach().cpu().float().numpy().ravel())
    parts.append(sd['out.bias'].detach().cpu().float().numpy().ravel())
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


class UfsmUpscaler:
    """Zero-PyTorch-CUDA-runtime 3D UNetUpscaler backed by libufsm_upscaler.so."""

    def __init__(self, ckpt_path: str | Path, device: str | int = 'cuda:0', prec: str = 'auto'):
        if prec not in _PREC_MAP:
            raise ValueError(f'Unknown ufsm precision {prec!r}; choose from {list(_PREC_MAP)}')
        if isinstance(device, str):
            if device == 'cpu':
                raise ValueError('UFSM backend requires a CUDA device (e.g. cuda:0)')
            dev_idx = int(device.split(':')[1]) if ':' in device else 0
        else:
            dev_idx = int(device)

        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        cfg: dict[str, Any] = dict(ckpt['config'])
        if cfg.get('arch', 'unet') != 'unet' or cfg.get('head', 'tri') != 'tri' or cfg.get('res_block', False):
            raise ValueError(f'UFSM backend supports plain UNet3DRestorer (head=tri, res_block=False); got {cfg}')

        self.cfg = cfg
        self.scale = int(cfg.get('scale', 2))
        self.use_dog = bool(cfg.get('use_dog', True))
        base_ch = int(cfg['base_ch'])

        flat = _pack_unet_weights(ckpt['state_dict'], self.scale)
        self._lib = _load_lib()
        err = ctypes.create_string_buffer(512)
        self._handle = self._lib.ufsm_up_create(
            dev_idx,
            _PREC_MAP[prec],
            int(self.use_dog),
            base_ch,
            self.scale,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(flat.size),
            err,
            512,
        )
        if not self._handle:
            raise RuntimeError(err.value.decode('utf-8', errors='replace') or 'ufsm_up_create failed')
        self.info = self._lib.ufsm_up_info(self._handle).decode('utf-8', errors='replace')

    def forward_z(self, z_vol: np.ndarray) -> np.ndarray:
        """Run 2x (or 1x) inference on a single z-scored (D, H, W) float32 numpy array."""
        z_c = np.ascontiguousarray(z_vol, dtype=np.float32)
        d, h, w = z_c.shape
        out = np.empty((d * self.scale, h * self.scale, w * self.scale), dtype=np.float32)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.ufsm_up_run(
            self._handle,
            z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            d,
            h,
            w,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err,
            512,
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


def try_create_ufsm(
    ckpt_path: str | Path,
    device: str | torch.device | int = 'cuda:0',
    prec: str = 'auto',
) -> UfsmUpscaler | None:
    """Return an initialized, smoke-tested UfsmUpscaler if compatible, else None."""
    if not _LIB_PATH.exists() or not torch.cuda.is_available():
        return None
    dev = torch.device(f'cuda:{device}') if isinstance(device, int) else torch.device(device)
    if dev.type != 'cuda':
        return None
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    try:
        maj, _ = torch.cuda.get_device_capability(dev_idx)
        if maj < 8:
            return None
        if prec == 'mxfp8' and maj < 12:
            return None
        runner = UfsmUpscaler(ckpt_path, device=dev_idx, prec=prec)
        _ = runner.forward_z(np.zeros((4, 4, 4), dtype=np.float32))
        return runner
    except Exception:
        return None
