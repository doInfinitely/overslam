"""Top-down views of the merged scene on the GPU: a textured aerial image and a
height-coded floor plan, both with a 1 m grid, in the pose frame (x east right,
z north up).

    python topdown.py --scene kingsrow.npz --out-prefix /mnt/d/ow_assets/kingsrow/top \
        --crop XMIN XMAX ZMIN ZMAX [--cell 0.1] [--y-top 120] [--street-y auto]

Outputs <prefix>_aerial.png (textured), <prefix>_plan.png (height bands: light =
within +-2.5 m of the street level, grey = 2.5..8 m above, dark = higher / roofs,
white = nothing), <prefix>_height.npy (float32 top height per pixel, map units).
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_render import Renderer, log  # noqa: E402


def ortho(l, r, b, t, n, f):
    M = np.zeros((4, 4), np.float32)
    M[0, 0] = 2 / (r - l)
    M[1, 1] = 2 / (t - b)
    M[2, 2] = -2 / (f - n)
    M[0, 3] = -(r + l) / (r - l)
    M[1, 3] = -(t + b) / (t - b)
    M[2, 3] = -(f + n) / (f - n)
    M[3, 3] = 1
    return M


def render_tile(R, x0, x1, zn0, zn1, y_top, y_bot, w, h):
    """Pose-frame crop [x0,x1] x [zn0,zn1] (z north).  Camera looks down -Y, image up = north."""
    cx = (x0 + x1) / 2
    czn = (zn0 + zn1) / 2
    eye = (cx, y_top, -czn)                 # map z = -z_north
    proj = ortho(-(x1 - x0) / 2, (x1 - x0) / 2, -(zn1 - zn0) / 2, (zn1 - zn0) / 2, 0.1, y_top - y_bot)
    img, depth = R.render(eye, (0, -1, 0), up=(0, 0, -1), proj=proj, size=(w, h), want_depth=True)
    # ortho depth: z_ndc in [0,1] -> distance = near + d*(far-near); height = y_top - dist
    dist = 0.1 + depth * (y_top - y_bot - 0.1)
    height = y_top - dist
    height[depth >= 0.9999] = np.nan
    return img, height


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--crop", type=float, nargs=4, required=True, metavar=("XMIN", "XMAX", "ZMIN", "ZMAX"))
    ap.add_argument("--cell", type=float, default=0.1)
    ap.add_argument("--y-top", type=float, default=150.0)
    ap.add_argument("--y-bot", type=float, default=-60.0)
    ap.add_argument("--street-y", type=float, default=None)
    ap.add_argument("--tex-size", type=int, default=512)
    ap.add_argument("--units-per-m", type=float, default=1.0)
    ap.add_argument("--tile", type=int, default=4096)
    args = ap.parse_args()
    xmin, xmax, zmin, zmax = args.crop
    W = int(round((xmax - xmin) / args.cell))
    H = int(round((zmax - zmin) / args.cell))
    R = Renderer(args.scene, 64, 64, 90.0, args.tex_size, args.units_per_m, ambient=0.9, sun=0.35, fog=0.0, msaa=1)
    aerial = np.zeros((H, W, 3), np.uint8)
    height = np.full((H, W), np.nan, np.float32)
    for ty in range(0, H, args.tile):
        for tx in range(0, W, args.tile):
            w = min(args.tile, W - tx)
            h = min(args.tile, H - ty)
            x0 = xmin + tx * args.cell
            x1 = x0 + w * args.cell
            zn1 = zmax - ty * args.cell
            zn0 = zn1 - h * args.cell
            img, hgt = render_tile(R, x0, x1, zn0, zn1, args.y_top, args.y_bot, w, h)
            aerial[ty:ty + h, tx:tx + w] = img
            height[ty:ty + h, tx:tx + w] = hgt
            log("tile", tx, ty, w, h)
    np.save(args.out_prefix + "_height.npy", height)
    valid = np.isfinite(height)
    if args.street_y is None:
        hist, edges = np.histogram(height[valid], bins=np.arange(np.nanmin(height), np.nanmax(height), 0.25))
        street = float(edges[np.argmax(hist)])
    else:
        street = args.street_y
    log("street level (map y): %.2f" % street)
    plan = np.full((H, W, 3), 255, np.uint8)
    rel = height - street
    plan[valid & (rel < 2.5) & (rel > -6)] = (225, 225, 225)
    plan[valid & (rel >= 2.5) & (rel < 8)] = (150, 150, 150)
    plan[valid & (rel >= 8)] = (70, 70, 70)
    plan[valid & (rel <= -6)] = (190, 215, 235)

    def grid(img, alpha):
        for gx in range(math.ceil(xmin), int(math.floor(xmax)) + 1):
            px = int(round((gx - xmin) / args.cell))
            if 0 <= px < W:
                col = np.array((40, 80, 255) if gx % 10 == 0 else (160, 190, 255), np.uint8)
                img[:, px] = (img[:, px] * (1 - alpha) + col * alpha).astype(np.uint8)
        for gz in range(math.ceil(zmin), int(math.floor(zmax)) + 1):
            py = int(round((zmax - gz) / args.cell))
            if 0 <= py < H:
                col = np.array((40, 80, 255) if gz % 10 == 0 else (160, 190, 255), np.uint8)
                img[py, :] = (img[py, :] * (1 - alpha) + col * alpha).astype(np.uint8)
        for gx in range(math.ceil(xmin), int(math.floor(xmax)) + 1):
            if gx % 10 == 0:
                px = int(round((gx - xmin) / args.cell))
                cv2.putText(img, "x=%d" % gx, (px + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1, cv2.LINE_AA)
        for gz in range(math.ceil(zmin), int(math.floor(zmax)) + 1):
            if gz % 10 == 0:
                py = int(round((zmax - gz) / args.cell))
                cv2.putText(img, "z=%d" % gz, (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1, cv2.LINE_AA)

    grid(plan, 0.9)
    aerial_bgr = aerial[:, :, ::-1].copy()
    grid(aerial_bgr, 0.5)
    cv2.imwrite(args.out_prefix + "_plan.png", plan)
    cv2.imwrite(args.out_prefix + "_aerial.png", aerial_bgr)
    log("wrote", args.out_prefix + "_{aerial,plan}.png", "%dx%d" % (W, H))


if __name__ == "__main__":
    main()
