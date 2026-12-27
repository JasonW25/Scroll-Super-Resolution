#!/usr/bin/env python3
"""Train the fast `lite16` (0.368M, UFSM-AutoDoG fp16) Auto-DoG Hybrid upscaler on OLD + VCTOMO pairs.

Key design:
  - Per-sample automatic DoG preprocessing (`DOG_AUTO`): computes s = std(z - G_0.6) / std(G_0.6 - G_2.5),
    alpha = clamp((s - 0.27) / 0.13, 0, 1), and blends (1 - alpha) * DOG_OLD + alpha * DOG_VCT
    independently for each item in a mixed [old, vctomo] batch.
  - Two-teacher distillation:
      * OLD crops (50%): 0.5 * GT + 0.5 * r7_clean.pt (48-ch old teacher)
      * VCTOMO crops (50%): 0.5 * GT + 0.5 * vct_c32_dogauto_band35_clean.pt (32-ch fsc_hi=0.1817 vctomo teacher)
  - Loss: L1 + grad_w * grad3d + band_w * fine_multiband_energy (no surf_anom_w).
  - RepConv3d algebraically folded to plain UNet3DRestorer(base_ch=16) + EMA 0.999 -> runs at ~16.1 ms (96^3)
    in `upscaler/libufsm_upscaler_autodog.so`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_vctomo_upscaler import (
    DOG_OLD_COEFS,
    DOG_SIGMAS,
    DOG_VCT_COEFS,
    DS_DIR,
    OLD_SCROLLS,
    VCT_SCROLLS,
    InputBuilder,
    RepUNet3DRestorer,
    evaluate_vct,
    load_pairs,
    multiband_energy_loss,
    random_psf_blur,
)
from upscaler.model import UNet3DRestorer, grad3d_loss


def load_frozen_teacher(path: Path, dev: torch.device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cf = ck['config']
    in_ch = int(cf.get('in_ch', 2 if cf.get('use_dog', True) else 1))
    m = UNet3DRestorer(in_ch=in_ch, base_ch=int(cf['base_ch']), scale=2).to(dev)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval().requires_grad_(False)
    dm = str(cf.get('dog_mode', 'standard'))
    if not cf.get('use_dog', True):
        dm = 'none'
    elif dm == 'standard':
        dm = 'vct' if ('dog_coefs' in cf and abs(float(cf['dog_coefs'][0]) - 0.474) < 0.1) else 'old'
    ib = InputBuilder(dm, dev, dog_coefs=cf.get('dog_coefs'))
    return torch.compile(m, dynamic=False), ib, dm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--base_ch', type=int, default=16)
    ap.add_argument('--dog_mode', default='auto', choices=['auto', 'aniso', 'none', 'old'])
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--crop', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--grad_w', type=float, default=1.0)
    ap.add_argument('--band_w', type=float, default=0.35)
    ap.add_argument('--bridge_p', type=float, default=0.0)
    ap.add_argument('--teacher_old', default=str(ROOT / 'weights/r7_clean.pt'))
    ap.add_argument('--teacher_vct', default=str(ROOT / 'weights/vct_c32_dogauto_band35_clean.pt'))
    ap.add_argument('--teacher_w', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    dev = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    in_ch = 1 if args.dog_mode == 'none' else 2
    raw_model = RepUNet3DRestorer(in_ch, args.base_ch, 2).to(dev)
    compiled = torch.compile(raw_model, dynamic=False)
    in_builder = InputBuilder(args.dog_mode, dev)
    print(f'=== Train Hybrid {Path(args.out).name} | ch={args.base_ch} dog={args.dog_mode} steps={args.steps} '
          f'grad_w={args.grad_w} band_w={args.band_w} bridge_p={args.bridge_p} ===', flush=True)

    tr_old_by, te_old_by = load_pairs(DS_DIR / 'pairs_sr2x_g057_v2', OLD_SCROLLS)
    tr_vct_by, te_vct_by = load_pairs(DS_DIR / 'pairs_sr2x_g057_vctomo', VCT_SCROLLS)

    t_old_mod, t_old_in, t_old_dm = load_frozen_teacher(Path(args.teacher_old), dev)
    t_vct_mod, t_vct_in, t_vct_dm = load_frozen_teacher(Path(args.teacher_vct), dev)
    print(f'  Teacher OLD: {Path(args.teacher_old).name} (dog={t_old_dm})', flush=True)
    print(f'  Teacher VCT: {Path(args.teacher_vct).name} (dog={t_vct_dm})', flush=True)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    params = list(raw_model.parameters())
    ema = [p.detach().float().clone() for p in params]

    margin = 8
    raw_model.train()
    t0 = time.time()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        z_list, y_list, dom_vct, is_bridge = [], [], [], []
        for _ in range(args.batch):
            use_vct = bool(np.random.rand() < 0.5)
            if use_vct:
                s = VCT_SCROLLS[int(np.random.randint(len(VCT_SCROLLS)))]
                cz, tz = tr_vct_by[s][int(np.random.randint(len(tr_vct_by[s])))]
            else:
                s = OLD_SCROLLS[int(np.random.randint(len(OLD_SCROLLS)))]
                cz, tz = tr_old_by[s][int(np.random.randint(len(tr_old_by[s])))]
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
            br = False
            if use_vct and args.bridge_p > 0.0 and np.random.rand() < args.bridge_p:
                xc = random_psf_blur(xc, float(np.random.uniform(0.20, 0.45)))
                br = True
            z_list.append(xc[None]); y_list.append(yc[None])
            dom_vct.append(use_vct); is_bridge.append(br)

        zb = torch.stack(z_list)
        yb = torch.stack(y_list)
        xb = in_builder(zb)

        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            p_old = t_old_mod(t_old_in(zb))[:, :, margin:-margin, margin:-margin, margin:-margin].float()
            p_vct = t_vct_mod(t_vct_in(zb))[:, :, margin:-margin, margin:-margin, margin:-margin].float()
        m_vct = torch.tensor(dom_vct, device=dev)[:, None, None, None, None]
        m_br = torch.tensor(is_bridge, device=dev)[:, None, None, None, None]
        t_tgt = torch.where(m_vct, p_vct, p_old)
        y_in = yb[:, :, margin:-margin, margin:-margin, margin:-margin].float()
        # Bridge crops use pure GT (teacher_w = 0) so blurred bridge inputs aren't pulled toward unblurred teacher bias
        t_tgt = torch.where(m_br, y_in, t_tgt)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred = compiled(xb)
            p_in = pred[:, :, margin:-margin, margin:-margin, margin:-margin].float()
            l_gt = F.l1_loss(p_in, y_in) + args.grad_w * grad3d_loss(p_in, y_in)
            l_t = F.l1_loss(p_in, t_tgt) + args.grad_w * grad3d_loss(p_in, t_tgt)
            loss = (1.0 - args.teacher_w) * l_gt + args.teacher_w * l_t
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
    save_model = raw_model.fold_to_unet()

    tx = torch.randn(1, in_ch, 24, 24, 24, device=dev)
    _tf = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        fdiff = float((raw_model(tx) - save_model(tx)).abs().max())
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = _tf
    print(f'  RepConv3d fold max_abs_diff = {fdiff:.2e}', flush=True)
    assert fdiff < 1e-4, fdiff

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        arch='unet', in_ch=in_ch, base_ch=args.base_ch, scale=2,
        use_dog=(args.dog_mode != 'none'),
        dog_mode=(args.dog_mode if args.dog_mode in ('auto', 'aniso') else 'standard'),
        dog_sigmas=list(DOG_SIGMAS),
        dog_coefs=list(DOG_OLD_COEFS),
        dog_coefs_old=list(DOG_OLD_COEFS),
        dog_coefs_vct=list(DOG_VCT_COEFS),
        head='tri', res_block=False, up2_blocks=1, up2_skip=False,
        steps=args.steps, grad_w=args.grad_w, band_w=args.band_w, bridge_p=args.bridge_p,
        teacher_old=Path(args.teacher_old).name, teacher_vct=Path(args.teacher_vct).name,
        old_scrolls=OLD_SCROLLS, vctomo_scrolls=VCT_SCROLLS,
        input='old + vctomo 8-9 um (auto-DoG)', seed=args.seed,
    )
    torch.save({'state_dict': {k: v.cpu() for k, v in save_model.state_dict().items()}, 'config': cfg}, out_p)
    print(f'Saved -> {out_p} ({(time.time()-t0)/60:.1f} min)', flush=True)

    ev_vct = evaluate_vct(save_model, in_builder, te_vct_by, dev)
    ev_old = evaluate_vct(save_model, in_builder, te_old_by, dev)
    print(f'VAL VCTOMO MEAN: {ev_vct["mean"]}', flush=True)
    for s, d in ev_vct['per_scroll'].items():
        print(f'  vct {s:5s}: {d}', flush=True)
    print(f'VAL OLD    MEAN: {ev_old["mean"]}', flush=True)
    for s, d in ev_old['per_scroll'].items():
        print(f'  old {s:5s}: {d}', flush=True)
    out_p.with_suffix('.eval.json').write_text(json.dumps(dict(config=cfg, eval_vct=ev_vct, eval_old=ev_old), indent=2))


if __name__ == '__main__':
    main()
