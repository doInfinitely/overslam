#!/usr/bin/env python3
"""Fit the keyframe poses to a frozen splat (the user's proposal, 2026-12-21).

After the splat has been trained as the keyframes' shared reality, hold it still and move the cameras: each
keyframe's position (3 translations in the world), heading (a yaw about the world's up axis, and a pitch about the
camera's right axis with --pitch) and a monotone remap of its DepthAnything depth (piecewise-linear in log depth, so
the depth term can only reshape the map's scale, never reorder it) descend on the same error the splat trained on:
masked L1 + SSIM against the frame and L1 on log depth against the splat's expected depth.  The frames the splat
never trained on (every --holdout-every'th) are fitted too and reported apart: a better fit on them is pose
information, not memorisation.  The refined poses go back to the map as burst_poses_<out>.npy for fit_energy.py,
and --write-dataset writes a dataset with them so the splat can be retrained from the moved cameras.

  python3 splat_pose_fit.py --data <dataset dir> --splat <run dir> --map kr5_redo2 --out burst_poses_splatfit.npy --write-dataset <dir>
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import cv2
import torch

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from splat_train import ssim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--splat", required=True, help="run dir holding splat.npz")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr-t", type=float, default=5e-3); ap.add_argument("--lr-r", type=float, default=2e-3)
    ap.add_argument("--pitch", action="store_true", help="also fit a pitch per keyframe")
    ap.add_argument("--depth-weight", type=float, default=0.5); ap.add_argument("--knots", type=int, default=8)
    ap.add_argument("--holdout-every", type=int, default=25)
    ap.add_argument("--map", default=None); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--out", default="burst_poses_splatfit.npy")
    ap.add_argument("--write-dataset", default=None, help="write the dataset again with the refined poses here (images, mask, depths linked)")
    a = ap.parse_args()
    from gsplat import rasterization
    dev = "cuda"; data = Path(a.data)
    D = np.load(data / "dataset.npz"); K0 = torch.tensor(D["K"], dtype=torch.float32, device=dev); W = int(D["width"]); H = int(D["height"])
    views = torch.tensor(D["viewmats"], dtype=torch.float32, device=dev); names = list(D["names"]); n = len(names)
    mask = torch.tensor(cv2.imread(str(data / "mask.png"), 0) > 0, device=dev).float()[..., None]
    imgs_u8 = torch.stack([torch.tensor(cv2.imread(str(data / "images" / nm))[..., ::-1].copy(), device=dev) for nm in names])
    depths = torch.tensor(np.load(data / "depths.npy"), device=dev) if a.depth_weight > 0 and (data / "depths.npy").exists() else None
    hold = np.zeros(n, bool); hold[::a.holdout_every] = True
    G = np.load(Path(a.splat) / "splat.npz")
    means = torch.tensor(G["means"], device=dev); quats = torch.tensor(G["quats"], device=dev); scales = torch.tensor(G["scales"], device=dev)
    opac = torch.tensor(G["opacities"], device=dev); cols = torch.tensor(G["colors"], device=dev)
    print(f"{n} keyframes ({int(hold.sum())} the splat never trained on), {len(means):,} frozen Gaussians")
    # per-keyframe parameters, separate tensors so Adam only touches the keyframe rendered this step
    tr = [torch.zeros(3, device=dev, requires_grad=True) for _ in range(n)]
    yaw = [torch.zeros(1, device=dev, requires_grad=True) for _ in range(n)]
    pit = [torch.zeros(1, device=dev, requires_grad=a.pitch) for _ in range(n)]
    K = a.knots; t_lo, t_hi = math.log(0.3), math.log(60.0); dt = (t_hi - t_lo) / (K - 1); knots_t = t_lo + dt * torch.arange(K, device=dev, dtype=torch.float32)
    dep = [torch.zeros(K, device=dev, requires_grad=depths is not None) for _ in range(n)]         # [0]: offset of the first knot, [1:]: log of each increment's factor
    groups = [{"params": tr, "lr": a.lr_t}, {"params": yaw, "lr": a.lr_r}]
    if a.pitch:
        groups.append({"params": pit, "lr": a.lr_r})
    if depths is not None:
        groups.append({"params": dep, "lr": 1e-2})
    opt = torch.optim.Adam(groups)
    steps = a.epochs * n; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / max(steps, 1), 1.0))))

    def view(i):
        """The refined world-to-camera matrix of keyframe i: yaw about the world's up axis, pitch about the camera's right axis, translation in the world."""
        M = views[i]; Rwc = M[:3, :3]; C = -Rwc.T @ M[:3, 3]; Rcw = Rwc.T
        c, s = torch.cos(yaw[i][0]), torch.sin(yaw[i][0]); z = torch.zeros((), device=dev); o = torch.ones((), device=dev)
        Ry = torch.stack([torch.stack([c, z, s]), torch.stack([z, o, z]), torch.stack([-s, z, c])])
        Rcw2 = Ry @ Rcw
        if a.pitch:
            cp, sp = torch.cos(pit[i][0]), torch.sin(pit[i][0])
            Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cp, -sp]), torch.stack([z, sp, cp])]); Rcw2 = Rcw2 @ Rx
        C2 = C + tr[i]; Rwc2 = Rcw2.T
        return torch.cat([torch.cat([Rwc2, (-Rwc2 @ C2)[:, None]], 1), torch.tensor([[0, 0, 0, 1.0]], device=dev)], 0)

    def remap(i, logd):
        """Monotone piecewise-linear remap of log depth for keyframe i (identity at the start)."""
        y = torch.cat([knots_t[:1] + dep[i][:1], dt * torch.exp(dep[i][1:])]).cumsum(0)
        x = logd.clamp(t_lo, t_hi - 1e-4); idx = ((x - t_lo) / dt).floor().long().clamp(0, K - 2); frac = (x - knots_t[idx]) / dt
        return y[idx] + frac * (y[idx + 1] - y[idx])

    def frame_loss(i, grad=True):
        vm = view(i)[None] if grad else view(i).detach()[None]
        img, alpha, _ = rasterization(means, quats, scales, opac, cols, vm, K0[None], W, H, packed=False, render_mode="RGB+ED" if depths is not None else "RGB")
        img = img[0]; alpha = alpha[0]; gt = imgs_u8[i].float() / 255.0; rgb = img[..., :3]
        l1 = (torch.abs(rgb - gt) * mask).sum() / (mask.sum() * 3); ls = 1.0 - ssim(rgb * mask, gt * mask)
        loss = 0.8 * l1 + 0.2 * ls; dterm = torch.zeros((), device=dev)
        if depths is not None:
            dz = depths[i].float(); ok = torch.isfinite(dz) & (mask[..., 0] > 0) & (alpha[..., 0] > 0.5) & (img[..., 3] > 0.3)
            if ok.sum() > 1000:
                dterm = torch.abs(torch.log(img[..., 3][ok]) - remap(i, torch.log(dz[ok]))).mean(); loss = loss + a.depth_weight * dterm
        mse = (((rgb - gt) ** 2) * mask).sum() / (mask.sum() * 3)
        return loss, float(l1), float(-10 * torch.log10(mse)), float(dterm)

    def evaluate(tag):
        with torch.no_grad():
            L = np.zeros(n); P = np.zeros(n); Dd = np.zeros(n)
            for i in range(n):
                _, L[i], P[i], Dd[i] = frame_loss(i, grad=False)
        print(f"  {tag}: trained-on keyframes L1 {L[~hold].mean():.4f} PSNR {P[~hold].mean():.2f} dB, held-out L1 {L[hold].mean():.4f} PSNR {P[hold].mean():.2f} dB, depth term {Dd.mean():.4f}", flush=True)
        return L, P

    t0 = time.time(); evaluate("before"); rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        tot = 0.0
        for i in rng.permutation(n):
            loss, _, _, _ = frame_loss(int(i)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss)
        if (ep + 1) % 5 == 0 or ep == 0:
            with torch.no_grad():
                tn = np.array([float(torch.linalg.norm(t)) for t in tr]); yw = np.degrees(np.array([float(y[0]) for y in yaw]))
            print(f"  epoch {ep + 1}: mean loss {tot / n:.4f}; translation median {np.median(tn):.3f} m p90 {np.percentile(tn, 90):.3f} max {tn.max():.2f}; |yaw| median {np.median(np.abs(yw)):.2f} deg max {np.abs(yw).max():.2f}; {time.time() - t0:.0f}s", flush=True)
    evaluate("after")
    with torch.no_grad():
        M = torch.stack([view(i) for i in range(n)]).cpu().numpy(); tn = np.array([float(torch.linalg.norm(t)) for t in tr]); yw = np.degrees(np.array([float(y[0]) for y in yaw]))
        if depths is not None:
            s5 = np.array([float(torch.exp(remap(i, torch.log(torch.tensor([5.0], device=dev))) - math.log(5.0))) for i in range(n)])
            s20 = np.array([float(torch.exp(remap(i, torch.log(torch.tensor([20.0], device=dev))) - math.log(20.0))) for i in range(n)])
            print(f"  depth remap: factor at 5 m p10/median/p90 {np.percentile(s5, 10):.2f}/{np.median(s5):.2f}/{np.percentile(s5, 90):.2f}, at 20 m {np.percentile(s20, 10):.2f}/{np.median(s20):.2f}/{np.percentile(s20, 90):.2f}")
    print(f"  pose moves: translation median {np.median(tn):.3f} m, p90 {np.percentile(tn, 90):.3f}, max {tn.max():.2f}; yaw median {np.median(np.abs(yw)):.2f} deg, max {np.abs(yw).max():.2f}" + (f"; pitch median {np.median(np.abs(np.degrees([float(p[0]) for p in pit]))):.2f} deg" if a.pitch else ""))
    cams2 = np.array([-M[i, :3, :3].T @ M[i, :3, 3] for i in range(n)])
    np.savez(Path(a.splat) / "pose_fit.npz", viewmats=M, cams=cams2, trans=np.array([t.detach().cpu().numpy() for t in tr]), yaw=np.array([float(y[0]) for y in yaw]))
    if a.map:
        import plane_model as PM  # noqa: F401  (the pose convention lives beside it)
        md = Path(a.maps_dir) / a.map; P = np.load(md / "burst_poses.npy").copy(); cam_h = float(D["cam_h"])
        for i, nm in enumerate(names):
            b = int(str(nm)[3:7]); Rwc = M[i, :3, :3]; C = -Rwc.T @ M[i, :3, 3]; Rcw = Rwc.T
            fwd = Rcw[:, 2]; P[b, 0] = C[0]; P[b, 1] = C[1] - cam_h; P[b, 2] = C[2]; P[b, 3] = math.atan2(fwd[0], fwd[2]); P[b, 4] = math.asin(float(np.clip(fwd[1], -1, 1)))
        np.save(md / a.out, P); print(f"-> {md / a.out}")
    if a.write_dataset:
        od = Path(a.write_dataset); od.mkdir(parents=True, exist_ok=True)
        for f in ("images", "mask.png", "depths.npy"):
            if not (od / f).exists() and (data / f).exists():
                os.symlink((data / f).resolve(), od / f)
        keep = {k: D[k] for k in D.files if k not in ("viewmats", "cams")}
        np.savez(od / "dataset.npz", viewmats=M.astype(np.float64), cams=cams2, **keep); print(f"-> {od}/dataset.npz with the refined poses")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
