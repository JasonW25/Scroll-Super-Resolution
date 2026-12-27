#!/usr/bin/env python3
"""Vctomo 2x CT upscaler training & held-out 91-patch evaluation harness.

Supports:
  - Custom DoG modes: 'old' (DOG_OLD), 'vct' (DOG_VCT fitted on vctomo), 'none' (1-ch, UFSM-native!), 'multi' (4-ch scale bank)
  - Widths: base_ch = 16, 32, 48; optional RepConv3d (algebraically folded into plain UNet3DRestorer for 0 overhead!)
  - Continuous PSF/blur augmentation on coarse vctomo inputs (bridging P_hi 0.11 -> 0.047 for 0306B/0343)
  - Optional mix of old pairs (hybrid mode) or pure vctomo pairs
  - Losses: L1 + grad_w * grad3d, optional surf_anom_w (pure-CT surface & anomaly weighting),
            optional band_w (multi-band DoG energy matching to counter MMSE HF collapse),
            optional teacher distillation (supports teacher having a DIFFERENT DoG mode than student!)
  - EMA 0.999 + Cosine LR + BF16 + torch.compile
  - Fast 91-patch held-out evaluation (r_all, r_pap, grad_r, fsc_hi, pow_hi) across 0139/0814/0009B/1203
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from upscaler.model import (
    UNet3DRestorer,
    _hann3d,
    _otsu_threshold,
    blur3d_batch,
    grad3d_loss,
    pure_ct_surf_anom_weights,
)

DS_DIR = Path('/mnt/raid0b/ct_cache/downsample_study')
SPLIT_JSON = DS_DIR / 'meta/region_split_6s_v3.json'
VCT_SCROLLS = ['0139', '0814', '0009B', '1203']
OLD_SCROLLS = ['0139', '0814', '0841', '0009B']

DOG_SIGMAS = (0.6, 1.2, 2.5, 5.0)
DOG_OLD_COEFS = (2.981, -3.092, 0.928, 0.153, 0.174)
DOG_VCT_COEFS = (0.474, 0.500, -0.217, 0.553, 0.056)


class RepConv3d(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_in, self.c_out = c_in, c_out
        self.c3 = nn.Conv3d(c_in, c_out, 3, padding=1, bias=True)
        self.c1 = nn.Conv3d(c_in, c_out, 1, bias=True)
        nn.init.zeros_(self.c1.weight)
        nn.init.zeros_(self.c1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c3(x) + self.c1(x)
        return y + x if self.c_in == self.c_out else y

    def fold(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.c3.weight.detach().float().clone()
        b = self.c3.bias.detach().float().clone()
        w[:, :, 1, 1, 1] += self.c1.weight.detach().float()[:, :, 0, 0, 0]
        b += self.c1.bias.detach().float()
        if self.c_in == self.c_out:
            idx = torch.arange(self.c_out, device=w.device)
            w[idx, idx, 1, 1, 1] += 1.0
        return w, b


class RepConvBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        g = next(g for g in range(min(8, c_out), 0, -1) if c_out % g == 0)
        self.block = nn.Sequential(
            RepConv3d(c_in, c_out), nn.GroupNorm(g, c_out), nn.SiLU(inplace=True),
            RepConv3d(c_out, c_out), nn.GroupNorm(g, c_out), nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class RepUNet3DRestorer(nn.Module):
    def __init__(self, in_ch: int = 2, base_ch: int = 16, scale: int = 2):
        super().__init__()
        self.in_ch, self.base_ch, self.scale = in_ch, base_ch, scale
        c = base_ch
        self.e1 = RepConvBlock3D(in_ch, c)
        self.e2 = RepConvBlock3D(c, c * 2)
        self.e3 = RepConvBlock3D(c * 2, c * 4)
        self.d2 = RepConvBlock3D(c * 4 + c * 2, c * 2)
        self.d1 = RepConvBlock3D(c * 2 + c, c)
        self.up2 = RepConvBlock3D(c, c)
        self.out = nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, :1]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool3d(s1, 2))
        b = self.e3(F.avg_pool3d(s2, 2))
        u2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode='trilinear', align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode='trilinear', align_corners=False), s1], 1))
        base = F.interpolate(base, scale_factor=2, mode='trilinear', align_corners=False)
        u1 = self.up2(F.interpolate(u1, scale_factor=2, mode='trilinear', align_corners=False))
        return base + self.out(u1)

    @torch.no_grad()
    def fold_to_unet(self) -> UNet3DRestorer:
        dst = UNet3DRestorer(in_ch=self.in_ch, base_ch=self.base_ch, scale=self.scale, head='tri', res_block=False)
        dst = dst.to(next(self.parameters()).device).eval()
        for blk_name in ('e1', 'e2', 'e3', 'd2', 'd1', 'up2'):
            sb = getattr(self, blk_name).block
            db = getattr(dst, blk_name).block
            for idx in (0, 3):
                w, b = sb[idx].fold()
                db[idx].weight.copy_(w)
                db[idx].bias.copy_(b)
            for idx in (1, 4):
                db[idx].weight.copy_(sb[idx].weight.detach())
                db[idx].bias.copy_(sb[idx].bias.detach())
        dst.out.weight.copy_(self.out.weight.detach())
        dst.out.bias.copy_(self.out.bias.detach())
        return dst


class InputBuilder(nn.Module):
    """Builds batched (B, C, D, H, W) input from z-scored (B, 1, D, H, W) tensor."""

    def __init__(self, dog_mode: str, dev: torch.device, dog_coefs=None):
        super().__init__()
        self.dog_mode = dog_mode
        if dog_coefs is not None:
            self.coefs = tuple(float(c) for c in dog_coefs)
        elif dog_mode == 'vct':
            self.coefs = DOG_VCT_COEFS
        else:
            self.coefs = DOG_OLD_COEFS
        self.kernels = []
        for sg in DOG_SIGMAS:
            r = int(-(-3.5 * sg // 1))
            ax = torch.arange(-r, r + 1, dtype=torch.float32, device=dev)
            k = torch.exp(-0.5 * (ax / sg) ** 2)
            self.kernels.append(k / k.sum())

    def _blur_xy(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r = k.numel() // 2
        for ax in (1, 2):  # Y (dim 3), X (dim 4)
            sh = [1, 1, 1, 1, 1]
            sh[2 + ax] = k.numel()
            pad = [0] * 6
            pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
            v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(sh))
        return v

    def _blur_z(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r = k.numel() // 2
        sh = [1, 1, k.numel(), 1, 1]
        return F.conv3d(F.pad(v, (0, 0, 0, 0, r, r), mode='replicate'), k.view(sh))

    def _blur(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return self._blur_z(self._blur_xy(v, k), k)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y = z.float()
        if self.dog_mode == 'none':
            return y
        if self.dog_mode == 'aniso':
            g0_xy = self._blur_xy(y, self.kernels[0])
            g0 = self._blur_z(g0_xy, self.kernels[0])
            g1 = self._blur(y, self.kernels[1])
            g2 = self._blur(y, self.kernels[2])
            g3 = self._blur(y, self.kernels[3])
            ref = (g0 - g2).std(dim=(1, 2, 3, 4), keepdim=True) + 1e-8
            s_xy = (y - g0_xy).std(dim=(1, 2, 3, 4), keepdim=True) / ref
            s_z = (g0_xy - g0).std(dim=(1, 2, 3, 4), keepdim=True) / ref
            a_xy = ((s_xy - 0.200) / 0.141).clamp(0.0, 1.0)
            a_z = ((s_z - 0.068) / 0.043).clamp(0.0, 1.0)
            wo = (1.7787, 0.4032, 1.1250, 0.4112, 1.0970, 1.0755)
            wv = (0.5588, 0.3639, 0.9662, 0.7539, 1.2745, 1.3299)
            w0 = (1.0 - a_xy) * wo[0] + a_xy * wv[0]
            w1 = (1.0 - a_z)  * wo[1] + a_z  * wv[1]
            w2 = (1.0 - a_xy) * wo[2] + a_xy * wv[2]
            w3 = (1.0 - a_xy) * wo[3] + a_xy * wv[3]
            w4 = (1.0 - a_xy) * wo[4] + a_xy * wv[4]
            w5 = (1.0 - a_xy) * wo[5] + a_xy * wv[5]
            out = w0 * y + (w1 - w0) * g0_xy + (w2 - w1) * g0 + (w3 - w2) * g1 + (w4 - w3) * g2 + (w5 - w4) * g3
            return torch.cat([y, out], dim=1)
        g0 = self._blur(y, self.kernels[0])
        g1 = self._blur(y, self.kernels[1])
        g2 = self._blur(y, self.kernels[2])
        if self.dog_mode == 'multi':
            return torch.cat([y, y - g0, g0 - g1, g1 - g2], dim=1)
        g3 = self._blur(y, self.kernels[3])
        if self.dog_mode == 'auto':
            s = (y - g0).std(dim=(1, 2, 3, 4), keepdim=True) / ((g0 - g2).std(dim=(1, 2, 3, 4), keepdim=True) + 1e-8)
            alpha = ((s - 0.27) / 0.13).clamp(0.0, 1.0)
            d_old = DOG_OLD_COEFS[0] * y + DOG_OLD_COEFS[1] * g0 + DOG_OLD_COEFS[2] * g1 + DOG_OLD_COEFS[3] * g2 + DOG_OLD_COEFS[4] * g3
            d_vct = DOG_VCT_COEFS[0] * y + DOG_VCT_COEFS[1] * g0 + DOG_VCT_COEFS[2] * g1 + DOG_VCT_COEFS[3] * g2 + DOG_VCT_COEFS[4] * g3
            return torch.cat([y, (1.0 - alpha) * d_old + alpha * d_vct], dim=1)
        out = self.coefs[0] * y + self.coefs[1] * g0 + self.coefs[2] * g1 + self.coefs[3] * g2 + self.coefs[4] * g3
        return torch.cat([y, out], dim=1)


def multiband_energy_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Match RMS amplitude of high-pass (x - G1.0) and mid-high (G1.0 - G2.2) DoG bands (proven Arm 5 sweet spot)."""
    p = pred.float(); t = tgt.float()
    p1, t1 = blur3d_batch(p, 1.0), blur3d_batch(t, 1.0)
    p2, t2 = blur3d_batch(p, 2.2), blur3d_batch(t, 2.2)
    loss = 0.0
    for pb, tb in ((p - p1, t - t1), (p1 - p2, t1 - t2)):
        ps = torch.sqrt(pb.square().mean(dim=(2, 3, 4)) + 1e-6)
        ts = torch.sqrt(tb.square().mean(dim=(2, 3, 4)) + 1e-6)
        loss = loss + F.l1_loss(ps, ts)
    return 0.5 * loss


def random_psf_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply continuous isotropic/mildly-anisotropic Gaussian blur to (D, H, W) coarse patch."""
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    ax = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = k / k.sum()
    v = x[None, None]
    for d in range(3):
        sh = [1, 1, 1, 1, 1]; sh[2 + d] = k.numel()
        pad = [0] * 6; pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(sh))
    v = v[0, 0]
    return (v - v.mean()) / (v.std() + 1e-8)


def load_pairs(pairs_dir: Path, scrolls: list[str], rmin: float = 0.85):
    sp = json.loads(SPLIT_JSON.read_text())['scrolls']
    tr_by, te_by = {}, {}
    for s in scrolls:
        files = sorted(glob.glob(str(pairs_dir / s / '*.npz')))
        out_ids = set(sp[s]['val']) | set(sp[s]['drop'])
        val_ids = set(sp[s]['val'])
        tr_by[s], te_by[s] = [], []
        for f in files:
            d = np.load(f)
            if float(d['r_gauss2']) < rmin:
                continue
            c = d['coarse'].astype(np.float32)
            t = d['box2'].astype(np.float32)
            cn = ((c - c.mean()) / (c.std() + 1e-8)).astype(np.float16)
            tn = ((t - t.mean()) / (t.std() + 1e-8)).astype(np.float16)
            stem = Path(f).stem
            if stem not in out_ids:
                tr_by[s].append((cn, tn))
            if stem in val_ids:
                te_by[s].append((cn, tn))
        print(f'  Loaded {pairs_dir.name}/{s:5s}: train={len(tr_by[s])} val={len(te_by[s])}', flush=True)
    return tr_by, te_by


@torch.no_grad()
def evaluate_vct(model: nn.Module, in_builder: InputBuilder, te_by: dict, dev: torch.device) -> dict:
    model.eval()
    m = 32; n_in = 192
    k = torch.fft.fftfreq(n_in, device=dev)
    kk = torch.sqrt(k[:, None, None]**2 + k[None, :, None]**2 + k[None, None, :]**2)
    bins = torch.linspace(0.0, 0.5, 17, device=dev)
    idx = torch.bucketize(kk.flatten(), bins[1:-1])
    cnt = torch.bincount(idx, minlength=16).clamp(min=1)
    hw = _hann3d(n_in, dev)

    def _corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))

    def _gmag(v):
        dz = v[2:, 1:-1, 1:-1] - v[:-2, 1:-1, 1:-1]
        dy = v[1:-1, 2:, 1:-1] - v[1:-1, :-2, 1:-1]
        dx = v[1:-1, 1:-1, 2:] - v[1:-1, 1:-1, :-2]
        return torch.sqrt(dz*dz + dy*dy + dx*dx + 1e-9)

    per_s = {}
    for s, plist in te_by.items():
        ms = []
        for c_np, t_np in plist:
            cv = torch.from_numpy(c_np).to(dev).float()
            cv = (cv - cv.mean()) / (cv.std() + 1e-8)
            tv = torch.from_numpy(t_np).to(dev).float()
            tv = (tv - tv.mean()) / (tv.std() + 1e-8)
            inp = in_builder(cv[None, None])
            # 2 slabs along Z so 48-ch fits comfortably on 12-16 GB
            D = inp.shape[2]
            outs = []
            for i in range(4):
                k0, k1 = i * (D // 4), (D if i == 3 else (i + 1) * (D // 4))
                z0 = max(0, ((k0 - 16) // 8) * 8)
                z1 = min(D, ((k1 + 16 + 7) // 8) * 8)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    po = model(inp[:, :, z0:z1].contiguous())[0, 0].float()
                outs.append(po[(k0 - z0) * 2:(k1 - z0) * 2].clone())
            pred = torch.cat(outs, 0)
            o = pred[m:-m, m:-m, m:-m]; o = (o - o.mean()) / (o.std() + 1e-8)
            b = tv[m:-m, m:-m, m:-m]; b = (b - b.mean()) / (b.std() + 1e-8)
            r_all = _corr(o, b)
            pap = b > _otsu_threshold(b)
            r_pap = _corr(o[pap], b[pap]) if pap.sum() > 1000 else r_all
            gr = _corr(_gmag(o), _gmag(b))
            fo = torch.fft.fftn(o * hw).flatten()
            fb = torch.fft.fftn(b * hw).flatten()
            po = torch.zeros(16, device=dev).index_add_(0, idx, fo.abs()**2) / cnt
            pb = torch.zeros(16, device=dev).index_add_(0, idx, fb.abs()**2) / cnt
            cob = torch.zeros(16, device=dev).index_add_(0, idx, (fo * fb.conj()).real) / cnt
            fsc = (cob / (torch.sqrt(po * pb) + 1e-12)).cpu().numpy()
            pow_r = (po / (pb + 1e-12)).cpu().numpy()
            ms.append((r_all, r_pap, gr, float(fsc[8:15].mean()), float(pow_r[8:15].mean())))
        arr = np.mean(ms, 0)
        per_s[s] = dict(r_all=round(float(arr[0]), 4), r_pap=round(float(arr[1]), 4), grad_r=round(float(arr[2]), 4), fsc_hi=round(float(arr[3]), 4), pow_hi=round(float(arr[4]), 4))
    mean_d = {k: round(float(np.mean([per_s[s][k] for s in per_s])), 4) for k in ('r_all', 'r_pap', 'grad_r', 'fsc_hi', 'pow_hi')}
    return dict(mean=mean_d, per_scroll=per_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--base_ch', type=int, default=32)
    ap.add_argument('--dog_mode', default='vct', choices=['old', 'vct', 'auto', 'aniso', 'none', 'multi'])
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--crop', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--grad_w', type=float, default=0.5)
    ap.add_argument('--surf_anom_w', type=float, default=0.0)
    ap.add_argument('--band_w', type=float, default=0.0)
    ap.add_argument('--blur_p', type=float, default=0.0, help='Prob of continuous PSF blur aug on coarse input')
    ap.add_argument('--blur_max', type=float, default=0.50, help='Max Gaussian blur sigma in native voxels')
    ap.add_argument('--old_mix', type=float, default=0.0, help='Fraction of batches from old pairs_sr2x_g057_v2 (0=pure vctomo)')
    ap.add_argument('--teacher', default='', help='Optional teacher checkpoint path for 0.5*GT + 0.5*Teacher distillation')
    ap.add_argument('--teacher_w', type=float, default=0.5)
    ap.add_argument('--no_rep', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--pairs', default='pairs_sr2x_g057_vctomo')
    args = ap.parse_args()

    dev = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    in_ch = {'none': 1, 'old': 2, 'vct': 2, 'auto': 2, 'aniso': 2, 'multi': 4}[args.dog_mode]
    use_rep = not args.no_rep
    raw_model: nn.Module = (RepUNet3DRestorer(in_ch, args.base_ch, 2) if use_rep else UNet3DRestorer(in_ch, args.base_ch, 2)).to(dev)
    compiled = torch.compile(raw_model, dynamic=False)
    in_builder = InputBuilder(args.dog_mode, dev)
    print(f'=== Train {Path(args.out).name} | ch={args.base_ch} dog={args.dog_mode}({in_ch}ch) rep={use_rep} steps={args.steps} '
          f'grad_w={args.grad_w} surf={args.surf_anom_w} band={args.band_w} blur=({args.blur_p},{args.blur_max}) old_mix={args.old_mix} ===', flush=True)

    tr_vct_by, te_vct_by = load_pairs(DS_DIR / args.pairs, VCT_SCROLLS)
    tr_vct_scrolls = list(tr_vct_by.keys())
    tr_old_by = None
    if args.old_mix > 0.0:
        tr_old_by, _ = load_pairs(DS_DIR / 'pairs_sr2x_g057_v2', OLD_SCROLLS)

    teacher_mod, teacher_in = None, None
    if args.teacher:
        tck = torch.load(args.teacher, map_location='cpu', weights_only=False)
        tcf = tck['config']
        t_in_ch = int(tcf.get('in_ch', 2 if tcf.get('use_dog', True) else 1))
        tm = UNet3DRestorer(in_ch=t_in_ch, base_ch=int(tcf['base_ch']), scale=2).to(dev)
        tm.load_state_dict(tck['state_dict'], strict=True)
        tm.eval().requires_grad_(False)
        teacher_mod = torch.compile(tm, dynamic=False)
        t_dmode = str(tcf.get('dog_mode', 'standard'))
        if not tcf.get('use_dog', True):
            t_dmode = 'none'
        elif t_dmode == 'standard':
            t_dmode = 'vct' if 'dog_coefs' in tcf and abs(float(tcf['dog_coefs'][0]) - 0.474) < 0.1 else 'old'
        teacher_in = InputBuilder(t_dmode, dev, dog_coefs=tcf.get('dog_coefs'))
        print(f'  Teacher: {Path(args.teacher).name} (ch={tcf["base_ch"]}, dog={t_dmode}, w={args.teacher_w})', flush=True)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    params = list(raw_model.parameters())
    ema = [p.detach().float().clone() for p in params]

    margin = 8
    raw_model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        z_list, y_list = [], []
        for _ in range(args.batch):
            use_old = (tr_old_by is not None) and (np.random.rand() < args.old_mix)
            if use_old:
                s = OLD_SCROLLS[int(np.random.randint(len(OLD_SCROLLS)))]
                pool = tr_old_by[s]
            else:
                s = tr_vct_scrolls[int(np.random.randint(len(tr_vct_scrolls)))]
                pool = tr_vct_by[s]
            cz, tz = pool[int(np.random.randint(len(pool)))]
            dp = cz.shape[0]
            z0 = int(np.random.randint(0, dp - args.crop + 1))
            y0 = int(np.random.randint(0, dp - args.crop + 1))
            x0 = int(np.random.randint(0, dp - args.crop + 1))
            xc = torch.from_numpy(cz[z0:z0 + args.crop, y0:y0 + args.crop, x0:x0 + args.crop].copy()).to(dev).float()
            yc = torch.from_numpy(tz[z0 * 2:(z0 + args.crop) * 2, y0 * 2:(y0 + args.crop) * 2, x0 * 2:(x0 + args.crop) * 2].copy()).to(dev).float()
            if np.random.rand() < 0.5: xc, yc = xc.flip(0), yc.flip(0)
            if np.random.rand() < 0.5: xc, yc = xc.flip(1), yc.flip(1)
            if np.random.rand() < 0.5: xc, yc = xc.flip(2), yc.flip(2)
            kr = int(np.random.randint(4))
            if kr > 0:
                xc = torch.rot90(xc, kr, dims=(1, 2))
                yc = torch.rot90(yc, kr, dims=(1, 2))
            if (not use_old) and args.blur_p > 0.0 and np.random.rand() < args.blur_p:
                sig = float(np.random.uniform(0.15, args.blur_max))
                xc = random_psf_blur(xc, sig)
            z_list.append(xc[None])
            y_list.append(yc[None])

        zb = torch.stack(z_list)   # (B, 1, C, C, C)
        yb = torch.stack(y_list)   # (B, 1, 2C, 2C, 2C)
        xb = in_builder(zb)

        t_in = None
        if teacher_mod is not None:
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tp = teacher_mod(teacher_in(zb))
            t_in = tp[:, :, margin:-margin, margin:-margin, margin:-margin].float()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred = compiled(xb)
            p_in = pred[:, :, margin:-margin, margin:-margin, margin:-margin].float()
            y_in = yb[:, :, margin:-margin, margin:-margin, margin:-margin].float()
            if args.surf_anom_w > 0.0:
                sw = args.surf_anom_w
                wv = pure_ct_surf_anom_weights(y_in.detach(), alpha_surf=3.0 * sw, alpha_anom=6.0 * sw)
                l_gt = (wv * (p_in - y_in).abs()).sum() / wv.sum().clamp(min=1.0) + args.grad_w * grad3d_loss(p_in, y_in)
            else:
                l_gt = F.l1_loss(p_in, y_in) + args.grad_w * grad3d_loss(p_in, y_in)
            if t_in is not None:
                l_t = F.l1_loss(p_in, t_in) + args.grad_w * grad3d_loss(p_in, t_in)
                loss = (1.0 - args.teacher_w) * l_gt + args.teacher_w * l_t
            else:
                loss = l_gt
            if args.band_w > 0.0:
                loss = loss + args.band_w * multiband_energy_loss(p_in, y_in)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()
        d_eff = min(0.999, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_mul_(ema, d_eff)
            torch._foreach_add_(ema, [p.detach().float() for p in params], alpha=1.0 - d_eff)

        if step % 2000 == 0 or step == 1:
            print(f'  step {step:5d}/{args.steps} loss={float(loss.detach()):.4f} ({(time.time()-t0)/60:.1f} min)', flush=True)

    with torch.no_grad():
        for p, e in zip(params, ema):
            p.data.copy_(e.to(p.dtype))
    raw_model.eval()

    if use_rep:
        save_model = raw_model.fold_to_unet()
        tx = torch.randn(1, in_ch, 24, 24, 24, device=dev)
        _tf = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            fdiff = float((raw_model(tx) - save_model(tx)).abs().max())
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = _tf
        print(f'  RepConv3d fold max_abs_diff = {fdiff:.2e}', flush=True)
        assert fdiff < 1e-4, fdiff
    else:
        save_model = raw_model

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        arch='unet', in_ch=in_ch, base_ch=args.base_ch, scale=2,
        use_dog=(args.dog_mode != 'none'),
        dog_mode=(args.dog_mode if args.dog_mode in ('multi', 'auto', 'aniso') else 'standard'),
        dog_sigmas=list(DOG_SIGMAS),
        dog_coefs=list(DOG_VCT_COEFS if args.dog_mode == 'vct' else DOG_OLD_COEFS),
        head='tri', res_block=False, up2_blocks=1, up2_skip=False,
        steps=args.steps, grad_w=args.grad_w, surf_anom_w=args.surf_anom_w, band_w=args.band_w,
        blur_p=args.blur_p, blur_max=args.blur_max, old_mix=args.old_mix,
        teacher=Path(args.teacher).name if args.teacher else '',
        train_scrolls=VCT_SCROLLS, pairs=args.pairs, seed=args.seed,
    )
    torch.save({'state_dict': {k: v.cpu() for k, v in save_model.state_dict().items()}, 'config': cfg}, out_p)
    print(f'Saved -> {out_p} ({(time.time()-t0)/60:.1f} min)', flush=True)

    ev = evaluate_vct(save_model, in_builder, te_vct_by, dev)
    print(f'VAL 91-patch vctomo MEAN: {ev["mean"]}', flush=True)
    for s, d in ev['per_scroll'].items():
        print(f'  {s:5s}: {d}', flush=True)
    out_p.with_suffix('.eval.json').write_text(json.dumps(dict(config=cfg, eval_vct=ev), indent=2))


if __name__ == '__main__':
    main()
