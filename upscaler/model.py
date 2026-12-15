"""Core 3D CT super-resolution & sharpening models, losses, and Hann-windowed spectral metrics.

Implements:
  - 5-term separable 3D Difference-of-Gaussians inverse filter (`dog_sharpen`, `DoGSharpen`)
    calibrated on paired native (~9.36 um / 1.2 m / 113 keV) vs 2.4 um / 0.2 m / 77-78 keV scans.
  - `UNet3DRestorer`: 3-level 3D U-Net with 2x trilinear-skip refinement head (3.30M params at base_ch=48).
  - Pure-CT surface gradient + papyrus high-pass anomaly importance weighting (`pure_ct_surf_anom_weights`).
  - 3D Hann-windowed sub-Nyquist Fourier Shell Correlation (`fsc_hi`) and power ratio (`pow_hi`) evaluation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DOG_SIGMAS = (0.6, 1.2, 2.5, 5.0)
DOG_COEFS = (2.981, -3.092, 0.928, 0.153, 0.174)

_GAUSS_CACHE: dict[tuple[float, str], torch.Tensor] = {}
_HANN_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _gauss_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    key = (round(float(sigma), 4), str(device))
    if key not in _GAUSS_CACHE:
        r = max(1, int(math.ceil(3.0 * sigma)))
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        _GAUSS_CACHE[key] = k / k.sum()
    return _GAUSS_CACHE[key]


def _dog_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = int(-(-3.5 * sigma // 1))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur3d(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on a (D, H, W) tensor with replicate padding."""
    if sigma <= 1e-4:
        return vol.float()
    k = _dog_kernel_1d(sigma, vol.device)
    r = k.numel() // 2
    v = vol.float()[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(shape))
    return v[0, 0]


def blur3d_batch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on a (B, C, D, H, W) tensor in fp32 with replicate padding."""
    if sigma <= 1e-4:
        return x.float()
    k = _gauss_kernel_1d(sigma, x.device)
    r = k.numel() // 2
    c = x.shape[1]
    v = x.float()
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = k.numel()
        w = k.view(shape).expand(c, 1, -1, -1, -1)
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode='replicate'), w, groups=c)
    return v


def dog_sharpen(
    vol: torch.Tensor,
    preserve_scale: bool = True,
    normalize: bool = True,
    sigmas: tuple[float, ...] = DOG_SIGMAS,
    coefs: tuple[float, ...] = DOG_COEFS,
) -> torch.Tensor:
    """Pure-math 5-term Spatial DoG inverse filter for native ~9 um overview CT.

    Sharpens sub-voxel edges (raw - G_0.6) while cancelling the 1.2 m phase-contrast halo
    (G_1.2..G_5.0). Set normalize=False when passing pre-z-scored crops/tiles.
    """
    v = vol.float()
    if normalize:
        mu = v.mean()
        sd = v.std().clamp(min=1e-6)
        vz = (v - mu) / sd
    else:
        vz = v
    out = coefs[0] * vz
    for c, s in zip(coefs[1:], sigmas):
        out = out + c * blur3d(vz, s)
    if not normalize:
        return out
    out = (out - out.mean()) / out.std().clamp(min=1e-6)
    return out * sd + mu if preserve_scale else out


class DoGSharpen(nn.Module):
    """Batched 5-term DoG filter module on (B, 1, D, H, W) tensors."""

    SIGMAS = DOG_SIGMAS
    COEFS = DOG_COEFS

    def __init__(self):
        super().__init__()
        for i, sg in enumerate(self.SIGMAS):
            r = int(-(-3.5 * sg // 1))
            x = torch.arange(-r, r + 1, dtype=torch.float32)
            k = torch.exp(-0.5 * (x / sg) ** 2)
            self.register_buffer(f'k{i}', k / k.sum(), persistent=False)

    def _blur(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r = k.numel() // 2
        for ax in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + ax] = k.numel()
            pad = [0] * 6
            pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
            v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(shape))
        return v

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=ct.device.type, enabled=False):
            y = ct.float()
            out = self.COEFS[0] * y
            for i, c in enumerate(self.COEFS[1:]):
                out = out + c * self._blur(y, getattr(self, f'k{i}'))
        return out.to(ct.dtype)


def build_input(z_vol: torch.Tensor, use_dog: bool = True) -> torch.Tensor:
    """Build (C, D, H, W) model input from a single z-scored (D, H, W) volume."""
    if not use_dog:
        return z_vol[None]
    return torch.stack([z_vol, dog_sharpen(z_vol, normalize=False)], dim=0)


class ConvBlock3D(nn.Module):
    """Two-layer 3x3x3 Conv + GroupNorm(<=8) + SiLU block with optional residual skip."""

    def __init__(self, c_in: int, c_out: int, res: bool = False):
        super().__init__()
        self.res = res
        g = next(g for g in range(min(8, c_out), 0, -1) if c_out % g == 0)
        self.block = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
        )
        if res:
            self.skip = nn.Identity() if c_in == c_out else nn.Conv3d(c_in, c_out, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return y + self.skip(x) if self.res else y


class UNet3DRestorer(nn.Module):
    """3-level 3D Residual U-Net supporting 1x restoration or 2x super-resolution.

    Starts identically to trilinear interpolation at initialization (zero-init output head).
    """

    def __init__(
        self,
        in_ch: int = 2,
        base_ch: int = 48,
        scale: int = 2,
        head: str = 'tri',
        res_block: bool = False,
        up2_blocks: int = 1,
        up2_skip: bool = False,
    ):
        super().__init__()
        self.head = head
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.scale = scale
        self.res_block = res_block
        self.up2_blocks = up2_blocks
        self.up2_skip = up2_skip
        c = base_ch
        self.e1 = ConvBlock3D(in_ch, c, res=res_block)
        self.e2 = ConvBlock3D(c, c * 2, res=res_block)
        self.e3 = ConvBlock3D(c * 2, c * 4, res=res_block)
        self.d2 = ConvBlock3D(c * 4 + c * 2, c * 2, res=res_block)
        self.d1 = ConvBlock3D(c * 2 + c, c, res=res_block)
        if scale == 2:
            up2_in = c + in_ch if up2_skip else c
            self.up2 = ConvBlock3D(up2_in, c, res=res_block)
            if up2_blocks > 1:
                self.up2_extra = nn.Sequential(*[ConvBlock3D(c, c, res=True) for _ in range(up2_blocks - 1)])
            if head == 'shuffle':
                self.expand = nn.Conv3d(c, 8 * c, 3, padding=1)
        self.out = nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward_trunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder + decoder at native 1x resolution; returns (base_2x_or_1x, u1_1x)."""
        base = x[:, :1]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool3d(s1, 2))
        b = self.e3(F.avg_pool3d(s2, 2))
        u2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode='trilinear', align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode='trilinear', align_corners=False), s1], 1))
        if self.scale == 2:
            base = F.interpolate(base, scale_factor=2, mode='trilinear', align_corners=False)
        return base, u1

    def forward_head(
        self,
        base: torch.Tensor,
        u1: torch.Tensor,
        x: torch.Tensor,
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """2x upsampling + refinement head + residual output projection."""
        if self.scale == 2:
            if self.head == 'shuffle':
                e = self.expand(u1)
                bs, c8, d, h, w = e.shape
                e = (
                    e.view(bs, c8 // 8, 2, 2, 2, d, h, w)
                    .permute(0, 1, 5, 2, 6, 3, 7, 4)
                    .reshape(bs, c8 // 8, 2 * d, 2 * h, 2 * w)
                )
                if self.up2_skip:
                    e = torch.cat([e, F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)], 1)
                u1 = self.up2(e)
            else:
                u1_up = F.interpolate(u1, scale_factor=2, mode='trilinear', align_corners=False)
                if self.up2_skip:
                    u1_up = torch.cat([u1_up, F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)], 1)
                u1 = self.up2(u1_up)
            if self.up2_blocks > 1:
                u1 = self.up2_extra(u1)
        out = base + self.out(u1)
        return (out, u1) if return_feat else out

    def forward(
        self,
        x: torch.Tensor,
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        base, u1 = self.forward_trunk(x)
        return self.forward_head(base, u1, x, return_feat=return_feat)


def load_upscaler(
    ckpt_path: str | Path,
    device: str | torch.device = 'cpu',
    compile_model: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained UNet3DRestorer checkpoint strictly in eval mode."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = dict(ckpt['config'])
    in_ch = int(cfg.get('in_ch', 2 if cfg.get('use_dog', True) else 1))
    model = UNet3DRestorer(
        in_ch=in_ch,
        base_ch=int(cfg['base_ch']),
        scale=int(cfg.get('scale', 2)),
        head=str(cfg.get('head', 'tri')),
        res_block=bool(cfg.get('res_block', False)),
        up2_blocks=int(cfg.get('up2_blocks', 1)),
        up2_skip=bool(cfg.get('up2_skip', False)),
    )
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model = model.to(device).eval()
    if compile_model:
        model = torch.compile(model)
    return model, cfg


def grad3d_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """3-axis finite-difference L1 gradient loss."""
    dz = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], tgt[:, :, 1:] - tgt[:, :, :-1])
    dy = F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1], tgt[:, :, :, 1:] - tgt[:, :, :, :-1])
    dx = F.l1_loss(pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1], tgt[:, :, :, :, 1:] - tgt[:, :, :, :, :-1])
    return (dz + dy + dx) / 3.0


def pure_ct_surf_anom_weights(
    y_tgt: torch.Tensor,
    alpha_surf: float = 3.0,
    alpha_anom: float = 6.0,
) -> torch.Tensor:
    """Pure-CT fine-target spatial importance weights (no external labels or models).

    Upweights sheet-air boundary gradients (sheet faces & tight inter-wrap gaps) and localized
    high-pass density deviations on papyrus walls relative to empty air (base weight 1.0).
    """
    y = y_tgt.float()
    vp = F.pad(y, (1, 1, 1, 1, 1, 1), mode='replicate')
    gz = 0.5 * (vp[:, :, 2:, 1:-1, 1:-1] - vp[:, :, :-2, 1:-1, 1:-1])
    gy = 0.5 * (vp[:, :, 1:-1, 2:, 1:-1] - vp[:, :, 1:-1, :-2, 1:-1])
    gx = 0.5 * (vp[:, :, 1:-1, 1:-1, 2:] - vp[:, :, 1:-1, 1:-1, :-2])
    gmag = torch.sqrt(gz * gz + gy * gy + gx * gx + 1e-6)
    g_norm = (gmag / (gmag.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)).clamp(0.0, 4.0)

    hp = (y - blur3d_batch(y, 1.8)).abs()
    pap = (y > 0.0).float()
    hp_norm = (hp / (hp.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)).clamp(0.0, 4.0) * pap

    w = 1.0 + alpha_surf * g_norm + alpha_anom * hp_norm
    return w / w.mean(dim=(2, 3, 4), keepdim=True).clamp(min=1e-6)


def _zscore(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / (v.std() + 1e-8)


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-9)


def _grad_mag(v: torch.Tensor) -> torch.Tensor:
    dz = v[2:, 1:-1, 1:-1] - v[:-2, 1:-1, 1:-1]
    dy = v[1:-1, 2:, 1:-1] - v[1:-1, :-2, 1:-1]
    dx = v[1:-1, 1:-1, 2:] - v[1:-1, 1:-1, :-2]
    return torch.sqrt(dz * dz + dy * dy + dx * dx + 1e-9)


def _otsu_threshold(v: torch.Tensor) -> torch.Tensor:
    x = v.flatten()[::8]
    lo, hi = float(x.min()), float(x.max())
    hist = torch.histc(x, bins=128, min=lo, max=hi)
    p = hist / (hist.sum() + 1e-9)
    bins = torch.linspace(lo, hi, 128, device=v.device)
    w0 = torch.cumsum(p, 0)
    w1 = 1.0 - w0
    mu0 = torch.cumsum(p * bins, 0) / (w0 + 1e-9)
    mu_t = (p * bins).sum()
    mu1 = (mu_t - torch.cumsum(p * bins, 0)) / (w1 + 1e-9)
    return bins[(w0 * w1 * (mu0 - mu1) ** 2).argmax()]


def _hann3d(n: int, device: torch.device) -> torch.Tensor:
    key = (int(n), str(device))
    if key not in _HANN_CACHE:
        w = torch.hann_window(n, periodic=False, device=device, dtype=torch.float32)
        _HANN_CACHE[key] = w[:, None, None] * w[None, :, None] * w[None, None, :]
    return _HANN_CACHE[key]


@torch.no_grad()
def _eval_slabs(model: nn.Module, inp: torch.Tensor, scale: int, n: int, margin: int) -> torch.Tensor:
    d_in = inp.shape[2]
    step = d_in // n
    outs = []
    use_amp = inp.device.type == 'cuda'
    for i in range(n):
        k0, k1 = i * step, (d_in if i == n - 1 else (i + 1) * step)
        z0 = max(0, ((k0 - margin) // 8) * 8)
        z1 = min(d_in, ((k1 + margin + 7) // 8) * 8)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            p = model(inp[:, :, z0:z1].contiguous())[0, 0].float()
        outs.append(p[(k0 - z0) * scale:(k1 - z0) * scale].clone())
        del p
        if use_amp:
            torch.cuda.empty_cache()
    return torch.cat(outs, 0)


@torch.no_grad()
def _eval_forward(model: nn.Module, inp: torch.Tensor, scale: int, margin: int = 24) -> torch.Tensor:
    use_amp = inp.device.type == 'cuda'
    try:
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            return model(inp)[0, 0].float()
    except torch.OutOfMemoryError:
        if use_amp:
            torch.cuda.empty_cache()
    for n in (2, 4, 8, 16):
        try:
            return _eval_slabs(model, inp, scale, n, margin)
        except torch.OutOfMemoryError:
            if use_amp:
                torch.cuda.empty_cache()
    raise torch.OutOfMemoryError('evaluate_pairs: OOM even with 16 z-slabs')


@torch.no_grad()
def evaluate_pairs(
    model: nn.Module,
    test_pairs: list[tuple[np.ndarray, np.ndarray]],
    scale: int = 2,
    use_dog: bool = True,
    device: str | torch.device = 'cuda:0',
) -> dict[str, Any]:
    """Evaluate 3D correlation, papyrus correlation, gradient correlation, and Hann-windowed FSC."""
    dev = torch.device(device)
    m = 16 * scale
    n_in = 96 * scale
    k = torch.fft.fftfreq(n_in, device=dev)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    bins = torch.linspace(0, 0.5, 17, device=dev)
    idx = torch.bucketize(kk.flatten(), bins[1:-1])
    cnt = torch.bincount(idx, minlength=16).clamp(min=1)
    hw = _hann3d(n_in, dev)

    metrics = []
    for c_np, t_np in test_pairs:
        c_vol = _zscore(torch.from_numpy(c_np).to(dev).float())
        t_vol = _zscore(torch.from_numpy(t_np).to(dev).float())
        inp = build_input(c_vol, use_dog=use_dog)[None]
        pred = _eval_forward(model, inp, scale)

        o = _zscore(pred[m:-m, m:-m, m:-m])
        b = _zscore(t_vol[m:-m, m:-m, m:-m])
        r_all = float(_corr(o, b))
        pap = b > _otsu_threshold(b)
        r_pap = float(_corr(o[pap], b[pap])) if pap.sum() > 1000 else r_all
        gr = float(_corr(_grad_mag(o), _grad_mag(b)))

        fo = torch.fft.fftn(o * hw).flatten()
        fb = torch.fft.fftn(b * hw).flatten()
        po = torch.zeros(16, device=dev).index_add_(0, idx, fo.abs() ** 2) / cnt
        pb = torch.zeros(16, device=dev).index_add_(0, idx, fb.abs() ** 2) / cnt
        cob = torch.zeros(16, device=dev).index_add_(0, idx, (fo * fb.conj()).real) / cnt
        fsc = (cob / (torch.sqrt(po * pb) + 1e-12)).cpu().numpy()
        pow_r = (po / (pb + 1e-12)).cpu().numpy()

        metrics.append({
            'r_all': r_all,
            'r_pap': r_pap,
            'grad_r': gr,
            'fsc_hi': float(fsc[8:15].mean()),
            'pow_hi': float(pow_r[8:15].mean()),
            'fsc': fsc,
            'pow_r': pow_r,
        })

    return {
        'r_all': float(np.mean([x['r_all'] for x in metrics])),
        'r_pap': float(np.mean([x['r_pap'] for x in metrics])),
        'grad_r': float(np.mean([x['grad_r'] for x in metrics])),
        'fsc_hi': float(np.mean([x['fsc_hi'] for x in metrics])),
        'pow_hi': float(np.mean([x['pow_hi'] for x in metrics])),
        'fsc_curve': np.mean([x['fsc'] for x in metrics], axis=0).tolist(),
        'pow_curve': np.mean([x['pow_r'] for x in metrics], axis=0).tolist(),
    }
