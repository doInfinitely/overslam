"""Floor plan of the merged scene with a 1 m grid, in the pose frame (x east right,
z north up).  Floors: upward-facing triangles whose height lies in [floor-lo, floor-hi]
(absolute map y), shaded by height (light = low).  Walls: triangles that are not
upward-facing and whose vertical span crosses the wall band [wall-lo, wall-hi]; their
xz outline is drawn in dark.  Bands are absolute heights, chosen for King's Row's
ground level (streets at y 0..3 m): floors [-3, 7], walls [3.5, 4.5].

    python floorplan.py <scene.npz> <out.png> --crop XMIN XMAX ZMIN ZMAX [--cell 0.1]
                        [--floor-lo -3 --floor-hi 7] [--wall-lo 3.5 --wall-hi 4.5]
"""
import argparse
import math

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--units-per-m", type=float, default=1.0)
    ap.add_argument("--cell", type=float, default=0.1, help="metres per pixel")
    ap.add_argument("--floor-lo", type=float, default=-3.0)
    ap.add_argument("--floor-hi", type=float, default=7.0)
    ap.add_argument("--wall-lo", type=float, default=3.5)
    ap.add_argument("--wall-hi", type=float, default=4.5)
    ap.add_argument("--crop", type=float, nargs=4, default=None, metavar=("XMIN", "XMAX", "ZMIN", "ZMAX"))
    ap.add_argument("--marks", type=float, nargs="*", default=[], help="x z pairs to mark (pose frame)")
    args = ap.parse_args()

    d = np.load(args.scene)
    V = d["vertices"].astype(np.float64) / args.units_per_m
    F = d["faces"].astype(np.int64)
    X, Y, Z = V[:, 0], V[:, 1], -V[:, 2]          # pose frame: z north = -z_map
    tri = np.stack([X[F], Y[F], Z[F]], axis=2)      # (M,3,3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    tri, n, ln = tri[ok], n[ok], ln[ok]
    n = n / ln[:, None]
    up = np.abs(n[:, 1]) > 0.7
    ylo = tri[:, :, 1].min(1)
    yhi = tri[:, :, 1].max(1)
    ymean = tri[:, :, 1].mean(1)
    if args.crop:
        xmin, xmax, zmin, zmax = args.crop
    else:
        xmin, xmax, zmin, zmax = X.min(), X.max(), Z.min(), Z.max()
    W = int(math.ceil((xmax - xmin) / args.cell)) + 1
    H = int(math.ceil((zmax - zmin) / args.cell)) + 1
    inside = (tri[:, :, 0].max(1) > xmin) & (tri[:, :, 0].min(1) < xmax) & (tri[:, :, 2].max(1) > zmin) & (tri[:, :, 2].min(1) < zmax)

    def to_px(t):
        px = (t[:, :, 0] - xmin) / args.cell
        py = (zmax - t[:, :, 2]) / args.cell
        return np.stack([px, py], axis=2)

    img = np.full((H, W, 3), 255, np.uint8)
    # floors, lowest drawn last so low (street) wins over elevated floors
    fl = inside & up & (ymean > args.floor_lo) & (ymean < args.floor_hi)
    idx = np.nonzero(fl)[0]
    idx = idx[np.argsort(-ymean[idx])]
    pts = to_px(tri[idx])
    span = max(1e-6, args.floor_hi - args.floor_lo)
    for k, i in enumerate(idx):
        f = (ymean[i] - args.floor_lo) / span            # 0 low .. 1 high
        g = int(235 - 110 * f)
        cv2.fillConvexPoly(img, np.round(pts[k]).astype(np.int32), (g, g, min(255, g + 15)), lineType=cv2.LINE_8)
    # walls
    wl = inside & (~up) & (yhi > args.wall_lo) & (ylo < args.wall_hi)
    pts = np.round(to_px(tri[wl])).astype(np.int32)
    cv2.polylines(img, list(pts), True, (50, 50, 50), 1, lineType=cv2.LINE_8)
    # grid
    for gx in range(math.ceil(xmin), int(math.floor(xmax)) + 1):
        px = int(round((gx - xmin) / args.cell))
        if 0 <= px < W:
            col = (60, 90, 255) if gx % 10 == 0 else (190, 210, 255)
            m = img[:, px].sum(1) > 600
            img[m, px] = col
    for gz in range(math.ceil(zmin), int(math.floor(zmax)) + 1):
        py = int(round((zmax - gz) / args.cell))
        if 0 <= py < H:
            col = (60, 90, 255) if gz % 10 == 0 else (190, 210, 255)
            m = img[py].sum(1) > 600
            img[py, m] = col
    for gx in range(math.ceil(xmin), int(math.floor(xmax)) + 1):
        if gx % 10 == 0:
            px = int(round((gx - xmin) / args.cell))
            cv2.putText(img, "x=%d" % gx, (px + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
    for gz in range(math.ceil(zmin), int(math.floor(zmax)) + 1):
        if gz % 10 == 0:
            py = int(round((zmax - gz) / args.cell))
            cv2.putText(img, "z=%d" % gz, (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
    mk = args.marks
    for i in range(0, len(mk) - 1, 2):
        px = int(round((mk[i] - xmin) / args.cell))
        py = int(round((zmax - mk[i + 1]) / args.cell))
        cv2.circle(img, (px, py), 8, (0, 0, 255), 2)
        cv2.putText(img, "%d" % (i // 2), (px + 10, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(args.out, img)
    print("wrote", args.out, img.shape, "floor tris", int(fl.sum()), "wall tris", int(wl.sum()))


if __name__ == "__main__":
    main()
