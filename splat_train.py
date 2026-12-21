#!/usr/bin/env python3
"""Gaussian splatting of a map's keyframes with gsplat: the consensus the plane pipeline never builds.

Every keyframe's pixels pull on the same set of Gaussians, so a wall that twenty keyframes saw ends up in one place,
where their rays agree, instead of twenty.  Inputs are splat_dataset.py's export (images, one HUD/weapon mask,
intrinsics, world-to-camera matrices, SIFT seed points).  Training: gsplat's rasteriser, masked L1 + SSIM, the
default densify-and-prune strategy, a few keyframes held out for a PSNR check.  Outputs: the Gaussians (means,
scales, quats, opacities, colours) as splat.npz, renders of the held-out keyframes beside the truth, and a render
from any requested vantage.

  python3 splat_train.py --data <dir> --iters 7000 --out <dir>/run1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """a, b: (H, W, 3) in 0..1.  Mean SSIM with an 11x11 Gaussian window."""
    x = a.permute(2, 0, 1)[None]; y = b.permute(2, 0, 1)[None]
    g = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32, device=a.device); w = (g @ g.T)[None, None].repeat(3, 1, 1, 1)
    mu_x = F.conv2d(x, w, padding=5, groups=3); mu_y = F.conv2d(y, w, padding=5, groups=3)
    sxx = F.conv2d(x * x, w, padding=5, groups=3) - mu_x ** 2; syy = F.conv2d(y * y, w, padding=5, groups=3) - mu_y ** 2; sxy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return s.mean()


def main():
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--holdout-every", type=int, default=25, help="every Nth keyframe is held out of training")
    ap.add_argument("--grid", type=float, default=0.0, help="also seed a grid of Gaussians at this spacing (m) in a corridor around the camera path (0 = SIFT points only)")
    ap.add_argument("--vantage", default="6.3,3.3,40.8,11,-8", help="x,y,z,yaw_deg,pitch_deg of a render at the end")
    ap.add_argument("--sh", type=int, default=0, help="spherical-harmonic degree for colour (0 = plain colour)")
    ap.add_argument("--max-gauss", type=int, default=2_000_000)
    ap.add_argument("--pose-opt", action="store_true", help="refine every keyframe's pose (a rigid correction each) after --pose-warmup iterations")
    ap.add_argument("--pose-warmup", type=int, default=1500); ap.add_argument("--pose-lr", type=float, default=3e-4)
    ap.add_argument("--grow-grad2d", type=float, default=0.0002)
    ap.add_argument("--subset", default=None, help="a:b keyframe index range to train on (one pass, for consistency tests)")
    ap.add_argument("--depth-weight", type=float, default=0.0, help="weight of an L1 term on log expected depth against the dataset's depth maps (0 = off)")
    ap.add_argument("--floater-every", type=int, default=0, help="turntable's floater suppression: every N iterations, a Gaussian that sits in front of the depth map's surface (closer than --floater-margin of it) in more than --floater-frac of the views that see it is removed (0 = off)")
    ap.add_argument("--floater-frac", type=float, default=0.3); ap.add_argument("--floater-margin", type=float, default=0.7)
    a = ap.parse_args()
    dev = "cuda"; data = Path(a.data); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = np.load(data / "dataset.npz"); K0 = torch.tensor(D["K"], dtype=torch.float32, device=dev); W = int(D["width"]); H = int(D["height"])
    views = torch.tensor(D["viewmats"], dtype=torch.float32, device=dev); names = list(D["names"]); cams = D["cams"]
    mask = torch.tensor(cv2.imread(str(data / "mask.png"), 0) > 0, device=dev).float()[..., None]
    imgs_u8 = torch.stack([torch.tensor(cv2.imread(str(data / "images" / n))[..., ::-1].copy(), device=dev) for n in names])              # uint8 on the GPU: 2,000 frames fit
    class _Imgs:
        def __getitem__(self, i):
            return imgs_u8[i].float() / 255.0
        def __len__(self):
            return len(imgs_u8)
    imgs = _Imgs()
    depths = torch.tensor(np.load(data / "depths.npy"), device=dev) if a.depth_weight > 0 and (data / "depths.npy").exists() else None            # float16 as stored
    n = len(names); hold = np.zeros(n, bool); hold[::a.holdout_every] = True
    use = np.ones(n, bool)
    if a.subset:
        lo_, hi_ = (int(v) for v in a.subset.split(":")); use[:] = False; use[lo_:hi_] = True
    train_idx = np.flatnonzero(~hold & use); hold_idx = np.flatnonzero(hold & use)
    if len(hold_idx) == 0:
        hold_idx = train_idx[:4]
    # initial Gaussians: the SIFT points (and optionally a grid along the path)
    pts = torch.tensor(D["points"], dtype=torch.float32, device=dev); cols = torch.tensor(D["point_colors"], dtype=torch.float32, device=dev) / 255.0
    if len(pts) < 1000 and (data / "depths.npy").exists():
        # no triangulated points (a replay without planes): seed from the depth maps, 60 random pixels per view
        dz = np.load(data / "depths.npy").astype(np.float32); Ki = np.linalg.inv(D["K"]); seeds = []; scol = []
        rs = np.random.default_rng(0); ims_np = imgs_u8.cpu().numpy()
        for i in range(n):
            ok = np.isfinite(dz[i]) & (cv2.imread(str(data / "mask.png"), 0) > 0); ys, xs = np.nonzero(ok)
            if len(ys) < 60:
                continue
            sel = rs.choice(len(ys), 60, replace=False); u = xs[sel]; v = ys[sel]; z = dz[i][v, u]
            Xc = (np.c_[u, v, np.ones(60)] @ Ki.T) * z[:, None]; M = D["viewmats"][i]; Xw = (Xc - M[:3, 3]) @ M[:3, :3]
            seeds.append(Xw); scol.append(ims_np[i][v, u])
        pts = torch.tensor(np.vstack(seeds), dtype=torch.float32, device=dev); cols = torch.tensor(np.vstack(scol), dtype=torch.float32, device=dev) / 255.0
        print(f"seeded {len(pts):,} Gaussians from the depth maps")
    if a.subset:
        Csub = torch.tensor(cams[use], dtype=torch.float32, device=dev); keep = torch.cdist(pts, Csub).min(1).values < 25.0; pts = pts[keep]; cols = cols[keep]
    if a.grid > 0:
        C = torch.tensor(cams, dtype=torch.float32, device=dev)
        lo = C.min(0).values - torch.tensor([10.0, 2.0, 10.0], device=dev); hi = C.max(0).values + torch.tensor([10.0, 8.0, 10.0], device=dev)
        gx = torch.arange(lo[0], hi[0], a.grid, device=dev); gy = torch.arange(lo[1], hi[1], a.grid, device=dev); gz = torch.arange(lo[2], hi[2], a.grid, device=dev)
        G = torch.stack(torch.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
        C = C[torch.tensor(use, device=dev)]
        d = torch.cdist(G, C).min(1).values; G = G[d < 12.0]                            # within 12 m of some camera position
        pts = torch.cat([pts, G]); cols = torch.cat([cols, torch.full((len(G), 3), 0.5, device=dev)])
        print(f"grid: {len(G):,} Gaussians at {a.grid} m spacing")
    N = len(pts)
    # scales from the nearest-neighbour distance, as 3DGS does
    from torch import cdist
    nn_d = []
    for i in range(0, N, 20000):
        dd = cdist(pts[i:i + 20000], pts[torch.randperm(N, device=dev)[:20000]]); dd[dd == 0] = 1e9; nn_d.append(dd.min(1).values)
    nn_d = torch.cat(nn_d).clamp(0.02, 0.3)
    params = torch.nn.ParameterDict(dict(
        means=torch.nn.Parameter(pts.clone()),
        scales=torch.nn.Parameter(torch.log(nn_d)[:, None].repeat(1, 3)),
        quats=torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1)),
        opacities=torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        colors=torch.nn.Parameter(torch.logit(cols.clamp(0.01, 0.99))),
    )).to(dev)
    lr = dict(means=1.6e-4 * 20.0, scales=5e-3, quats=1e-3, opacities=5e-2, colors=2.5e-3)       # means lr scaled by the scene's extent (~20 m)
    opts = {k: torch.optim.Adam([v], lr=lr[k], eps=1e-15) for k, v in params.items()}
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=int(a.iters * 0.6), reset_every=3000, refine_every=100, prune_opa=0.005, grow_grad2d=a.grow_grad2d, grow_scale3d=0.01, prune_scale3d=0.2)
    # pose refinement: a rigid correction per keyframe, applied in the camera frame (left-multiplied onto the world-to-camera matrix)
    cam_rot = torch.zeros(n, 3, device=dev, requires_grad=a.pose_opt); cam_tr = torch.zeros(n, 3, device=dev, requires_grad=a.pose_opt)
    pose_opt = torch.optim.Adam([cam_rot, cam_tr], lr=a.pose_lr) if a.pose_opt else None
    def se3(rv, tv):
        th = torch.linalg.norm(rv) + 1e-9; k = rv / th; Kx = torch.stack([torch.stack([torch.zeros((), device=dev), -k[2], k[1]]), torch.stack([k[2], torch.zeros((), device=dev), -k[0]]), torch.stack([-k[1], k[0], torch.zeros((), device=dev)])])
        R = torch.eye(3, device=dev) + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)
        M = torch.eye(4, device=dev); M = torch.cat([torch.cat([R, tv[:, None]], 1), M[3:4]], 0); return M
    strategy.check_sanity(params, opts); state = strategy.initialize_state(scene_scale=20.0)
    def render(idx, means=None, refine=True):
        vm = views[idx]
        if a.pose_opt and refine:
            vm = se3(cam_rot[idx], cam_tr[idx]) @ vm
        vm = vm[None]; Ks = K0[None]
        img, alpha, info = rasterization(params["means"] if means is None else means, F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"]), vm, Ks, W, H, packed=False, absgrad=False,
                                         render_mode="RGB+ED" if depths is not None else "RGB")
        return img[0], alpha[0], info
    t0 = time.time(); rng = np.random.default_rng(0)
    for it in range(a.iters):
        i = int(rng.choice(train_idx)); gt = imgs[i]
        img, alpha, info = render(i)
        strategy.step_pre_backward(params, opts, state, it, info)
        rgb = img[..., :3]
        l1 = (torch.abs(rgb - gt) * mask).sum() / (mask.sum() * 3); ls = 1.0 - ssim(rgb * mask, gt * mask)
        loss = 0.8 * l1 + 0.2 * ls
        if depths is not None:
            dz = depths[i].float(); ok = torch.isfinite(dz) & (mask[..., 0] > 0) & (alpha[..., 0] > 0.5) & (img[..., 3] > 0.3)
            if ok.sum() > 1000:
                loss = loss + a.depth_weight * torch.abs(torch.log(img[..., 3][ok]) - torch.log(dz[ok])).mean()
        loss.backward()
        strategy.step_post_backward(params, opts, state, it, info, packed=False)
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if pose_opt is not None:
            if it >= a.pose_warmup:
                pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
        if len(params["means"]) > a.max_gauss:
            strategy.refine_stop_iter = it                                               # stop growing
        if a.floater_every and depths is not None and it > 0 and it % a.floater_every == 0 and it < int(a.iters * 0.9):
            with torch.no_grad():
                M = params["means"]; Ng = len(M); seen = torch.zeros(Ng, device=dev); front = torch.zeros(Ng, device=dev)
                sample = rng.choice(train_idx, min(80, len(train_idx)), replace=False)
                for j in sample:
                    vm = views[int(j)]
                    if a.pose_opt:
                        vm = se3(cam_rot[int(j)], cam_tr[int(j)]) @ vm
                    Xc = M @ vm[:3, :3].T + vm[:3, 3]; z = Xc[:, 2]; ok = z > 0.3
                    u = Xc[:, 0] / torch.where(ok, z, torch.ones_like(z)) * K0[0, 0] + K0[0, 2]; v = Xc[:, 1] / torch.where(ok, z, torch.ones_like(z)) * K0[1, 1] + K0[1, 2]
                    ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
                    dz = depths[int(j)][v.clamp(0, H - 1).long(), u.clamp(0, W - 1).long()].float(); okd = ok & torch.isfinite(dz) & (mask[..., 0][v.clamp(0, H - 1).long(), u.clamp(0, W - 1).long()] > 0)
                    seen += okd.float(); front += (okd & (z < a.floater_margin * dz)).float()
                fl = (seen >= 3) & (front / seen.clamp(min=1) > a.floater_frac)
                params["opacities"].data[fl] = -10.0                                        # gone at the next prune
                print(f"  iter {it}: floater suppression removed {int(fl.sum()):,} of {Ng:,} Gaussians", flush=True)
        if it % 500 == 0 or it == a.iters - 1:
            with torch.no_grad():
                ps = []
                for j in hold_idx[:8]:
                    im, _, _ = render(int(j), refine=False); im = im[..., :3]; mse = (((im - imgs[j]) ** 2) * mask).sum() / (mask.sum() * 3); ps.append(float(-10 * torch.log10(mse)))
            print(f"  iter {it:5d}: loss {float(loss):.4f} (l1 {float(l1):.4f}), {len(params['means']):,} Gaussians, held-out PSNR {np.mean(ps):.2f} dB, {time.time() - t0:.0f}s", flush=True)
    # outputs
    with torch.no_grad():
        if a.pose_opt:
            tr = cam_tr.detach().cpu().numpy(); rot = np.degrees(np.linalg.norm(cam_rot.detach().cpu().numpy(), axis=1)); tn = np.linalg.norm(tr, axis=1)
            print(f"  pose corrections: translation median {np.median(tn):.2f} m, p90 {np.percentile(tn, 90):.2f}, max {tn.max():.2f}; rotation median {np.median(rot):.2f} deg, max {rot.max():.2f}")
            np.savez(out / "pose_corrections.npz", rot=cam_rot.detach().cpu().numpy(), trans=tr)
        np.savez(out / "splat.npz", means=params["means"].cpu().numpy(), scales=torch.exp(params["scales"]).cpu().numpy(), quats=F.normalize(params["quats"], dim=-1).cpu().numpy(),
                 opacities=torch.sigmoid(params["opacities"]).cpu().numpy(), colors=torch.sigmoid(params["colors"]).cpu().numpy())
        rows = []
        for j in hold_idx[:6]:
            im, _, _ = render(int(j)); im = im[..., :3]; rows.append(np.hstack([(imgs[j].cpu().numpy()[..., ::-1] * 255).astype(np.uint8), (im.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)]))
        cv2.imwrite(str(out / "holdout.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        # the vantage: build its view matrix like splat_dataset does
        import sys; sys.path.insert(0, "/home/remy/overslam"); import plane_model as PM
        x, y, z, yaw, pitch = (float(v) for v in a.vantage.split(","))
        Rcw = np.stack([PM.cam_to_world(e, math.radians(yaw), math.radians(pitch)) for e in np.eye(3)], 1); Cv = np.array([x, y, z]); M = np.eye(4); M[:3, :3] = Rcw.T; M[:3, 3] = -Rcw.T @ Cv
        Wd, Hd = 1280, 720; fr = (Wd / 2) / math.tan(math.radians(90) / 2); Kv = torch.tensor([[[fr, 0, Wd / 2], [0, fr, Hd / 2], [0, 0, 1]]], dtype=torch.float32, device=dev)
        img, alpha, _ = rasterization(params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"]),
                                      torch.tensor(M, dtype=torch.float32, device=dev)[None], Kv, Wd, Hd)
        cv2.imwrite(str(out / "vantage.jpg"), (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"-> {out}/splat.npz ({len(params['means']):,} Gaussians), holdout.jpg, vantage.jpg; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
