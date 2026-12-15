#!/usr/bin/env python3
"""Download paired ~9um/2.4um surface patches from Vesuvius S3 and build PSF-matched 2x SR pairs.

Uses:
  - data/meta/patch_manifest.json (949 surface-centered patch anchors across 6 scrolls)
  - data/meta/transforms.json     (S3 URLs, shapes, fine->coarse affines, and z-caps)
  - data/meta/psf_measure.json    (per-scroll fine ESF p25 for Lindeberg variance-exact Gaussian targets)

Each cached pair in data/pairs/<scroll>/<id>.npz contains:
  - coarse   : (128, 128, 128) float16 native ~8.64-9.366 um volume
  - box2     : (256, 256, 256) float16 registered, PSF-matched (sigma_t=0.57 out vx) 2x target
  - r_gauss2 : float32 registration correlation (default training filter r_gauss2 >= 0.85)

Usage:
  python prepare_pairs.py --scrolls 0139,0814,0841,0009B
  python prepare_pairs.py --scrolls 0139,0814,0841,0009B,0846A,1203 --sigma-t 0.57
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import requests
from scipy.special import ive
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
META_DIR = HERE / 'data/meta'
RAW_DIR = HERE / 'data/raw_patches'
PAIRS_DIR = HERE / 'data/pairs'
HALF_F = 300
M = 16


def _fetch_chunk(url: str, key: tuple[int, int, int]) -> np.ndarray:
    full_url = url + '/'.join(map(str, key))
    for attempt in range(6):
        try:
            r = requests.get(full_url, timeout=(30, 120))
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    if r.status_code in (403, 404):
        return np.zeros((128, 128, 128), dtype=np.uint8)
    r.raise_for_status()
    return np.frombuffer(r.content, dtype=np.uint8).reshape(128, 128, 128)


def _fetch_block(url: str, lo: list[int], hi: list[int], workers: int = 16) -> np.ndarray:
    c0 = [l // 128 for l in lo]
    c1 = [(h - 1) // 128 for h in hi]
    keys = [
        (a, b, c)
        for a in range(c0[0], c1[0] + 1)
        for b in range(c0[1], c1[1] + 1)
        for c in range(c0[2], c1[2] + 1)
    ]
    with ThreadPoolExecutor(workers) as ex:
        data = dict(zip(keys, ex.map(lambda k: _fetch_chunk(url, k), keys)))
    big = np.zeros([(c1[i] - c0[i] + 1) * 128 for i in range(3)], dtype=np.uint8)
    for (a, b, c), v in data.items():
        z0, y0, x0 = (a - c0[0]) * 128, (b - c0[1]) * 128, (c - c0[2]) * 128
        big[z0:z0 + 128, y0:y0 + 128, x0:x0 + 128] = v
    s = [lo[i] - c0[i] * 128 for i in range(3)]
    return big[s[0]:s[0] + hi[0] - lo[0], s[1]:s[1] + hi[1] - lo[1], s[2]:s[2] + hi[2] - lo[2]]


def _gauss1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = int(np.ceil(3.5 * sigma))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma * sigma))
    return k / k.sum()


def _gauss1d_exact(sigma: float, device: torch.device) -> torch.Tensor:
    """Lindeberg discrete Gaussian T(n; t) = exp(-t) I_n(t) with exact discrete variance t=sigma^2."""
    if sigma <= 1e-6:
        return torch.tensor([1.0], device=device, dtype=torch.float32)
    t = float(sigma) ** 2
    r = max(1, int(np.ceil(3.5 * sigma + 1.0)))
    n = np.arange(-r, r + 1)
    k = ive(np.abs(n), t).astype(np.float64)
    k /= k.sum()
    return torch.tensor(k, device=device, dtype=torch.float32)


def _sep_conv3d(v: torch.Tensor, ks: tuple[torch.Tensor, ...]) -> torch.Tensor:
    v = v[None, None]
    for ax, k in enumerate(ks):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = len(k)
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = len(k) // 2
        v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(shape))
    return v[0, 0]


def _sample_trilinear(vol: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    d = torch.tensor(vol.shape, device=vol.device, dtype=torch.float32)
    g = (2.0 * pts / (d - 1.0) - 1.0).flip(-1).view(1, 1, 1, -1, 3)
    return F.grid_sample(vol[None, None], g, align_corners=True).view(-1)


def _catmull_weights(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
    t2 = t * t
    t3 = t2 * t
    return (
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    )


def _sample_cubic(vol: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Low-VRAM 3D Catmull-Rom cubic interpolation at continuous coordinates (N, 3)."""
    d, h, w = vol.shape
    pz, py, px = pts[:, 0], pts[:, 1], pts[:, 2]
    iz, iy, ix = torch.floor(pz).long(), torch.floor(py).long(), torch.floor(px).long()
    wz = _catmull_weights(pz - iz.float())
    wy = _catmull_weights(py - iy.float())
    wx = _catmull_weights(px - ix.float())
    zs = [(iz + o).clamp(0, d - 1) for o in (-1, 0, 1, 2)]
    ys = [(iy + o).clamp(0, h - 1) for o in (-1, 0, 1, 2)]
    xs = [(ix + o).clamp(0, w - 1) for o in (-1, 0, 1, 2)]
    out = torch.zeros(pts.shape[0], device=vol.device, dtype=torch.float32)
    for a in range(4):
        za, wza = zs[a], wz[a]
        for b in range(4):
            yb, wzab = ys[b], wza * wy[b]
            for c in range(4):
                out.add_(vol[za, yb, xs[c]] * (wzab * wx[c]))
    return out


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description='Download & cache PSF-matched 2x SR pairs from Vesuvius S3')
    ap.add_argument('--scrolls', default='0139,0814,0841,0009B', help='Comma-separated scroll IDs')
    ap.add_argument('--sigma-t', type=float, default=0.57, help='Target PSF sigma in output voxels')
    ap.add_argument('--max-per-scroll', type=int, default=0, help='Optional cap per scroll (0 = all in manifest)')
    ap.add_argument('--raw-dir', default=str(RAW_DIR))
    ap.add_argument('--out-dir', default=str(PAIRS_DIR))
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    dev = torch.device(args.device)
    transforms = json.loads((META_DIR / 'transforms.json').read_text())
    manifest = json.loads((META_DIR / 'patch_manifest.json').read_text())
    psf_meta = json.loads((META_DIR / 'psf_measure.json').read_text())

    g48 = torch.stack(
        torch.meshgrid(*[torch.arange(M, 128 - M, 2, device=dev, dtype=torch.float32)] * 3, indexing='ij'),
        -1,
    ).reshape(-1, 3)
    allg128 = torch.stack(
        torch.meshgrid(*[torch.arange(128, device=dev, dtype=torch.float32)] * 3, indexing='ij'),
        -1,
    ).reshape(-1, 3)
    sub256 = torch.arange(256, device=dev, dtype=torch.float32) * 0.5 - 0.25
    gk = (_gauss1d(2.0, dev),) * 3
    gk3 = (_gauss1d(3.0, dev),) * 3
    gk15 = (_gauss1d(1.5, dev),) * 3

    t0 = time.time()
    for s in args.scrolls.split(','):
        tf = transforms[s]
        pm = psf_meta[s]
        rows = manifest[s]
        if args.max_per_scroll > 0:
            rows = rows[:args.max_per_scroll]

        a_mat = np.array(tf['transformation_matrix'])[:, :3]
        ainv_t = torch.tensor(np.linalg.inv(a_mat[::-1, ::-1]).astype(np.float32), device=dev)

        um_f = float(pm['fine_um'])
        um_out = float(pm['native_um']) / 2.0
        sf = float(pm['esf_fine_vx']['p25']) * um_f
        st = args.sigma_t * um_out
        if st <= sf:
            raise ValueError(f'{s}: target sigma_t ({st:.2f} um) must exceed fine ESF ({sf:.2f} um)')
        sk = float(np.sqrt(st ** 2 - sf ** 2) / um_f)
        kb = (_gauss1d_exact(sk, dev),) * 3

        raw_scroll = Path(args.raw_dir) / s
        out_scroll = Path(args.out_dir) / s
        raw_scroll.mkdir(parents=True, exist_ok=True)
        out_scroll.mkdir(parents=True, exist_ok=True)

        zcap = tf.get('zcap')
        rs = []
        for idx, row in enumerate(rows, 1):
            pid = row['id']
            out_f = out_scroll / f'{pid}.npz'
            if out_f.exists():
                rs.append(float(np.load(out_f)['r_gauss2']))
                continue

            raw_f = raw_scroll / f'{pid}.npz'
            if raw_f.exists():
                d = np.load(raw_f)
                c_np, f_np = d['coarse'], d['fine']
                co = np.array(d['coarse_origin'], dtype=np.float32)
                fo = np.array(d['fine_origin'], dtype=np.float32)
                ce = np.array(d['centre'], dtype=np.float32)
                fc = np.array(d['fine_centre'], dtype=np.float32)
            else:
                co_i = row['coarse_origin']
                fc_i = [int(round(x)) for x in row['fine_centre']]
                lo_f = [x - HALF_F for x in fc_i]
                if zcap is not None:
                    assert co_i[0] + 128 <= zcap['coarse_z_max'], (s, pid, co_i)
                    assert lo_f[0] + 2 * HALF_F <= zcap['fine_z_max'], (s, pid, lo_f)
                c_np = _fetch_block(tf['coarse_url'], co_i, [x + 128 for x in co_i], workers=args.workers)
                f_np = _fetch_block(tf['fine_url'], lo_f, [x + 2 * HALF_F for x in lo_f], workers=args.workers)
                co = np.array(co_i, dtype=np.float32)
                fo = np.array(lo_f, dtype=np.float32)
                ce = np.array(row['centre'], dtype=np.float32)
                fc = np.array(row['fine_centre'], dtype=np.float32)
                np.savez(raw_f, coarse=c_np, fine=f_np, coarse_origin=co, fine_origin=fo, centre=ce, fine_centre=fc)

            c_t = torch.tensor(c_np, device=dev, dtype=torch.float32)
            f_t = torch.tensor(f_np, device=dev, dtype=torch.float32)
            cc = torch.tensor(ce - co, device=dev, dtype=torch.float32)
            fc_t = torch.tensor(fc - fo, device=dev, dtype=torch.float32)

            base48 = fc_t + (g48 - cc) @ ainv_t.T
            cv48 = c_t[M:128 - M:2, M:128 - M:2, M:128 - M:2].reshape(-1)
            valid48 = cv48 > 0

            shift = torch.zeros(3, device=dev, requires_grad=True)
            lin = torch.zeros(3, 3, device=dev, requires_grad=True)

            # 2-stage coarse-to-fine local affine refinement
            with torch.no_grad():
                g_vol = _sep_conv3d(f_t, gk3)
            opt = torch.optim.Adam([{'params': [shift], 'lr': 0.5}, {'params': [lin], 'lr': 0.004}])
            for step in range(50):
                opt.zero_grad()
                l_mat = torch.eye(3, device=dev) + lin
                pts = fc_t + shift + (base48 - fc_t) @ l_mat.T
                loss = -_corr(_sample_trilinear(g_vol, pts)[valid48], cv48[valid48])
                loss.backward()
                opt.step()
                if step == 30:
                    for pg in opt.param_groups:
                        pg['lr'] *= 0.25
            del g_vol

            with torch.no_grad():
                g_vol = _sep_conv3d(f_t, gk15)
            opt = torch.optim.Adam([{'params': [shift], 'lr': 0.1}, {'params': [lin], 'lr': 0.001}])
            for step in range(60):
                opt.zero_grad()
                l_mat = torch.eye(3, device=dev) + lin
                pts = fc_t + shift + (base48 - fc_t) @ l_mat.T
                loss = -_corr(_sample_trilinear(g_vol, pts)[valid48], cv48[valid48])
                loss.backward()
                opt.step()
                if step == 30:
                    for pg in opt.param_groups:
                        pg['lr'] *= 0.2
            del g_vol

            with torch.no_grad():
                g_vol = _sep_conv3d(f_t, gk)
                l_mat = torch.eye(3, device=dev) + lin
                m_mat = ainv_t.T @ l_mat.T
                pts128 = fc_t + shift + (allg128 - cc) @ m_mat
                g2 = _sample_trilinear(g_vol, pts128).view(128, 128, 128)
                r_g2 = float(_corr(g2[M:-M, M:-M, M:-M], c_t[M:-M, M:-M, M:-M]))
                del g_vol
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()

                f_box2 = _sep_conv3d(f_t, kb)
                box2_out = np.empty((256, 256, 256), dtype=np.float16)
                for z0 in range(0, 256, 32):
                    zz = sub256[z0:z0 + 32]
                    g_slab = torch.stack(torch.meshgrid(zz, sub256, sub256, indexing='ij'), -1).reshape(-1, 3)
                    pts_slab = fc_t + shift + (g_slab - cc) @ m_mat
                    vals = _sample_cubic(f_box2, pts_slab).view(len(zz), 256, 256)
                    box2_out[z0:z0 + 32] = vals.cpu().numpy().astype(np.float16)

                np.savez(
                    out_f,
                    coarse=c_np.astype(np.float16),
                    box2=box2_out,
                    r_gauss2=np.float32(r_g2),
                )
                rs.append(r_g2)
            del c_t, f_t, f_box2
            if idx % 20 == 0 or idx == len(rows):
                print(f'[{s}] {idx}/{len(rows)} pairs ready (med r={np.median(rs):.4f}) [{time.time() - t0:.1f}s]', flush=True)

        print(f'{s}: cached {len(rs)} pairs (min r={min(rs):.4f}, med r={np.median(rs):.4f})', flush=True)


if __name__ == '__main__':
    main()
