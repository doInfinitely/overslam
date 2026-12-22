#!/usr/bin/env python3
"""Render a tour through a trained splat along its own keyframe poses, and export the Gaussians as a standard 3DGS .ply.

  python3 splat_tour.py <dataset dir> <run dir> <out.mp4> <first keyframe> <last keyframe>

Writes <out>.raw.mp4 (mp4v; re-encode with ffmpeg for players) and, through splat_export.py, <out>.ply + <out>.cams.json.  The world frame is left-handed, so the
view rotations have determinant -1 and scipy Rotation/Slerp silently flip an axis (every tour faced backwards until the
user noticed, 2026-12-21): the interpolation uses the relative rotation through cv2.Rodrigues instead.
"""
import sys, math, numpy as np, cv2, torch, torch.nn.functional as F
from gsplat import rasterization
data, run, out_mp4, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
dev = "cuda"; D = np.load(f"{data}/dataset.npz"); views = D["viewmats"]; Z = np.load(f"{run}/splat.npz")
means = torch.tensor(Z["means"], device=dev); quats = torch.tensor(Z["quats"], device=dev); scales = torch.tensor(Z["scales"], device=dev); opac = torch.tensor(Z["opacities"], device=dev); cols = torch.tensor(Z["colors"], device=dev)
Wd, Hd = 960, 540; f = (Wd / 2) / math.tan(math.radians(103) / 2); K = torch.tensor([[[f, 0, Wd / 2], [0, f, Hd / 2], [0, 0, 1]]], dtype=torch.float32, device=dev)
def render(M):
    img, alpha, _ = rasterization(means, quats, scales, opac, cols, torch.tensor(M, dtype=torch.float32, device=dev)[None], K, Wd, Hd)
    return (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
# the world frame is left-handed, so the view matrices have determinant -1: scipy's Rotation would silently flip an axis
# (the camera then looks backwards).  Interpolate with the relative rotation A^T B, which is proper.
vw = cv2.VideoWriter(out_mp4 + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 12, (Wd, Hd)); n = 0
for i in range(lo, min(hi, len(views)) - 1):
    A, B = views[i], views[i + 1]; RA, RB = A[:3, :3], B[:3, :3]
    CA, CB = -RA.T @ A[:3, 3], -RB.T @ B[:3, 3]
    rv, _ = cv2.Rodrigues(RA.T @ RB)
    for s in (0.0, 0.5):
        Rh, _ = cv2.Rodrigues(rv * s); R = RA @ Rh; C = (1 - s) * CA + s * CB; M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ C
        fr = render(M); cv2.putText(fr, f"keyframe {i}{'' if s == 0 else '+'}  ({len(means):,} Gaussians)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); vw.write(fr); n += 1
vw.release(); print(f"{n} frames ->", out_mp4)
from splat_export import export
export(data, run, out_mp4.replace(".mp4", ".ply"), lo, hi)
