#!/usr/bin/env python3
"""Train and evaluate UNet3DRestorer 2x super-resolution models.

Presets:
  --preset r7_clean     : 4 scrolls (0139,0814,0841,0009B), L1 + 0.5*grad3d, 4000 steps (48 ch)
  --preset r7_lite32    : 4 scrolls (0139,0814,0841,0009B), L1 + 0.5*grad3d, 4000 steps (32 ch)
  --preset r7_lite16    : 4 scrolls (0139,0814,0841,0009B), L1 + 0.5*grad3d, 4000 steps (16 ch)
  --preset r10_surfanom : 6 scrolls (+0846A,1203), pure-CT surface & anomaly weighting (--surf-anom-w 0.5)

Usage:
  # Train #1 champion recipe (r7_clean)
  python train.py --preset r7_clean --out runs/r7_clean.pt

  # Train Tensor-Core-aligned Lite variants (32 ch / 16 ch)
  python train.py --preset r7_lite32 --out runs/r7_lite32.pt
  python train.py --preset r7_lite16 --out runs/r7_lite16.pt

  # Train 6-scroll surface+anomaly weighted recipe (r10_v3_surfanom)
  python train.py --preset r10_surfanom --out runs/r10_v3_surfanom.pt

  # Evaluate a checkpoint on the held-out region split
  python train.py --preset r7_clean --eval-only weights/r7_clean.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from upscaler import (
    UNet3DRestorer,
    build_input,
    dog_sharpen,
    evaluate_pairs,
    grad3d_loss,
    load_upscaler,
    pure_ct_surf_anom_weights,
)

HERE = Path(__file__).resolve().parent
META_DIR = HERE / 'data/meta'
DEFAULT_PAIRS = HERE / 'data/pairs'


class _Baseline(torch.nn.Module):
    def __init__(self, ch: int, scale: int):
        super().__init__()
        self.ch = ch
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x[:, self.ch:self.ch + 1].float()
        return y if self.scale == 1 else F.interpolate(y, scale_factor=2, mode='trilinear', align_corners=False)


def _short(res: dict) -> dict:
    return {k: round(v, 4) for k, v in res.items() if k not in ('fsc_curve', 'pow_curve')}


def load_pairs(pairs_dir: Path, scrolls: list[str], rmin: float = 0.85):
    pairs, pair_ids = {}, {}
    for s in scrolls:
        files = sorted(glob.glob(str(pairs_dir / s / '*.npz')))
        if not files:
            raise FileNotFoundError(f'No cached pairs in {pairs_dir / s}. Run prepare_pairs.py first.')
        pairs[s], pair_ids[s] = [], []
        for f in files:
            d = np.load(f)
            if float(d['r_gauss2']) >= rmin:
                pair_ids[s].append(Path(f).stem)
                c = d['coarse'].astype(np.float32)
                t = d['box2'].astype(np.float32)
                cn = ((c - c.mean()) / (c.std() + 1e-8)).astype(np.float16)
                tn = ((t - t.mean()) / (t.std() + 1e-8)).astype(np.float16)
                pairs[s].append((cn, tn))
        print(f'Loaded {s}: {len(pairs[s])} pairs', flush=True)
    return pairs, pair_ids


def train_model(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
    dev: torch.device,
) -> tuple[UNet3DRestorer, torch.nn.Module]:
    in_ch = 2 if args.use_dog else 1
    raw_model = UNet3DRestorer(in_ch=in_ch, base_ch=args.channels, scale=2).to(dev)
    model = raw_model if args.no_compile else torch.compile(raw_model)
    print(f'[unet] params {sum(p.numel() for p in raw_model.parameters()) / 1e6:.3f}M', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    n_tr = len(train_pairs)
    use_amp = dev.type == 'cuda'
    model.train()
    log_every = max(1, args.steps // 5)

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        xs, ys = [], []
        for _ in range(args.batch):
            cz, tz = train_pairs[int(np.random.randint(n_tr))]
            d_patch = cz.shape[0]
            z0 = int(np.random.randint(0, d_patch - args.crop + 1))
            y0 = int(np.random.randint(0, d_patch - args.crop + 1))
            x0 = int(np.random.randint(0, d_patch - args.crop + 1))
            xc = torch.from_numpy(cz[z0:z0 + args.crop, y0:y0 + args.crop, x0:x0 + args.crop]).to(dev).float()
            yc = torch.from_numpy(
                tz[z0 * 2:(z0 + args.crop) * 2, y0 * 2:(y0 + args.crop) * 2, x0 * 2:(x0 + args.crop) * 2]
            ).to(dev).float()

            # 16 CT-valid symmetries (z/y/x flips + xy 90-degree rotations)
            if np.random.rand() < 0.5:
                xc, yc = xc.flip(0), yc.flip(0)
            if np.random.rand() < 0.5:
                xc, yc = xc.flip(1), yc.flip(1)
            if np.random.rand() < 0.5:
                xc, yc = xc.flip(2), yc.flip(2)
            krot = int(np.random.randint(4))
            if krot > 0:
                xc = torch.rot90(xc, krot, dims=(1, 2))
                yc = torch.rot90(yc, krot, dims=(1, 2))

            xs.append(build_input(xc, use_dog=args.use_dog))
            ys.append(yc[None])

        xb = torch.stack(xs)
        yb = torch.stack(ys)

        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            pred = model(xb)
            m = args.loss_margin
            p_in = pred[:, :, m:-m, m:-m, m:-m]
            y_in = yb[:, :, m:-m, m:-m, m:-m]
            if args.surf_anom_w > 0.0:
                sw = args.surf_anom_w
                wv = pure_ct_surf_anom_weights(y_in.detach(), alpha_surf=3.0 * sw, alpha_anom=6.0 * sw)
                loss = (wv * (p_in - y_in).abs()).sum() / wv.sum().clamp(min=1.0) + 0.5 * grad3d_loss(p_in, y_in)
            else:
                loss = F.l1_loss(p_in, y_in) + 0.5 * grad3d_loss(p_in, y_in)

        loss.backward()
        opt.step()
        sched.step()

        if step % log_every == 0:
            with torch.no_grad():
                tri = F.interpolate(xb[:, :1].float(), scale_factor=2, mode='trilinear', align_corners=False)
                t_in = tri[:, :, m:-m, m:-m, m:-m]
                l_tri = float(F.l1_loss(t_in, y_in.float()) + 0.5 * grad3d_loss(t_in, y_in.float()))
            print(f'  step {step:4d}/{args.steps} loss={float(loss.detach()):.4f} (trilinear {l_tri:.4f})', flush=True)

    raw_model.eval()
    return raw_model, model


def main() -> None:
    ap = argparse.ArgumentParser(description='Train & evaluate UNet3DRestorer 2x CT upscaler')
    ap.add_argument('--preset', choices=['r7_clean', 'r7_lite32', 'r7_lite16', 'r10_surfanom'], default='r7_clean')
    ap.add_argument('--pairs-dir', default=str(DEFAULT_PAIRS))
    ap.add_argument('--split-json', default=None)
    ap.add_argument('--scrolls', default=None)
    ap.add_argument('--channels', type=int, default=None)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--crop', type=int, default=48)
    ap.add_argument('--loss-margin', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--surf-anom-w', type=float, default=None)
    ap.add_argument('--no-dog', action='store_true')
    ap.add_argument('--no-compile', action='store_true')
    ap.add_argument('--rmin', type=float, default=0.85)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=None)
    ap.add_argument('--eval-only', default=None, help='Evaluate an existing checkpoint on the split')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    if args.preset in ('r7_clean', 'r7_lite32', 'r7_lite16'):
        default_scrolls = '0139,0814,0841,0009B'
        default_split = str(META_DIR / 'region_split_4s.json')
        default_surf_w = 0.0
        default_ch = {'r7_clean': 48, 'r7_lite32': 32, 'r7_lite16': 16}[args.preset]
        default_out = str(HERE / f'runs/{args.preset}.pt')
    else:
        default_scrolls = '0139,0814,0841,0009B,0846A,1203'
        default_split = str(META_DIR / 'region_split_6s.json')
        default_surf_w = 0.5
        default_ch = 48
        default_out = str(HERE / 'runs/r10_v3_surfanom.pt')

    scrolls = (args.scrolls or default_scrolls).split(',')
    split_path = Path(args.split_json or default_split)
    args.channels = default_ch if args.channels is None else int(args.channels)
    args.surf_anom_w = default_surf_w if args.surf_anom_w is None else float(args.surf_anom_w)
    args.use_dog = not args.no_dog
    out_path = Path(args.out or default_out)
    dev = torch.device(args.device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    pairs, pair_ids = load_pairs(Path(args.pairs_dir), scrolls, rmin=args.rmin)
    sp = json.loads(split_path.read_text())['scrolls']
    tr, te_by = [], {}
    for s in scrolls:
        out_ids = set(sp[s]['val']) | set(sp[s]['drop'])
        val_ids = set(sp[s]['val'])
        s_tr = [p for p, i in zip(pairs[s], pair_ids[s]) if i not in out_ids]
        s_te = [p for p, i in zip(pairs[s], pair_ids[s]) if i in val_ids]
        tr.extend(s_tr)
        te_by[s] = s_te
    te = [p for s in scrolls for p in te_by[s]]
    print(f'Split: {len(tr)} train / {len(te)} val patches across {scrolls}', flush=True)

    res = {}
    for name, ch in (('raw', 0), ('dog', 1))[:2 if args.use_dog else 1]:
        res[name] = evaluate_pairs(_Baseline(ch, 2).to(dev), te, scale=2, use_dog=args.use_dog, device=dev)
        print(f'  {name:4s} {_short(res[name])}', flush=True)

    if args.eval_only:
        eval_model, _ = load_upscaler(args.eval_only, device=dev, compile_model=False)
    else:
        raw_model, trained_model = train_model(tr, args, dev)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {
            'arch': 'unet',
            'in_ch': 2 if args.use_dog else 1,
            'base_ch': args.channels,
            'scale': 2,
            'use_dog': args.use_dog,
            'head': 'tri',
            'res_block': False,
            'up2_blocks': 1,
            'up2_skip': False,
            'surf_anom_w': args.surf_anom_w,
            'sigma_t': 0.57,
            'crop': args.crop,
            'lr': args.lr,
            'steps': args.steps,
            'seed': args.seed,
            'train_scrolls': scrolls,
        }
        torch.save({'state_dict': raw_model.state_dict(), 'config': cfg}, out_path)
        print(f'Saved checkpoint -> {out_path}', flush=True)
        eval_model = raw_model

    res['net'] = evaluate_pairs(eval_model, te, scale=2, use_dog=args.use_dog, device=dev)
    print(f'  net  {_short(res["net"])} [{time.time() - t0:.1f}s]', flush=True)
    for s in scrolls:
        if te_by[s]:
            rb = evaluate_pairs(_Baseline(0, 2).to(dev), te_by[s], scale=2, use_dog=args.use_dog, device=dev)
            rn = evaluate_pairs(eval_model, te_by[s], scale=2, use_dog=args.use_dog, device=dev)
            res[f'raw_{s}'], res[f'net_{s}'] = rb, rn
            print(f'  {s:6s} raw {_short(rb)} | net {_short(rn)}', flush=True)

    if not args.eval_only:
        res_path = out_path.with_suffix('.results.json')
        res_path.write_text(json.dumps({'args': vars(args), 'results': res}, indent=1))
        print(f'Saved results -> {res_path}', flush=True)


if __name__ == '__main__':
    main()
