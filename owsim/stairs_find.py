"""Find staircases: cells of a ground-level height map whose slope is stair-like
(0.4..0.8) over a run of >= 3 m with a total rise >= min_rise.

    python stairs_find.py <scene.npz> [--crop XMIN XMAX ZMIN ZMAX] [--cell 0.25] [--min-rise 2.0]
                          [--y-max 9] [--out heightmap.npy]
Prints candidate flights: bottom/top (pose frame), rise, heading (deg, right turn from north).
"""
import argparse
import math
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_render import FloorQuery  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--crop", type=float, nargs=4, default=[-130, 70, -70, 110])
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--min-rise", type=float, default=2.0)
    ap.add_argument("--y-min", type=float, default=-6.0)
    ap.add_argument("--y-max", type=float, default=9.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = np.load(args.scene)
    fq = FloorQuery(d["vertices"], d["faces"])
    xmin, xmax, zmin, zmax = args.crop
    xs = np.arange(xmin, xmax, args.cell)
    zs = np.arange(zmin, zmax, args.cell)
    H = np.full((len(zs), len(xs)), np.nan)
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            hs = fq.heights(x, -z)
            hs = hs[(hs >= args.y_min) & (hs <= args.y_max)]
            if len(hs):
                H[j, i] = hs[0]          # highest surface below y_max (roofs excluded)
    if args.out:
        np.save(args.out, H)
    # stair-like slope: look along 8 directions for runs
    cands = []
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    run_cells = int(round(3.0 / args.cell))
    for (di, dj) in dirs:
        step = args.cell * math.hypot(di, dj)
        for j in range(len(zs)):
            for i in range(len(xs)):
                # walk along the direction while the local slope stays stair-like
                h0 = H[j, i]
                if np.isnan(h0):
                    continue
                k = 1
                last = h0
                ok = True
                while True:
                    jj, ii = j + dj * k, i + di * k
                    if jj < 0 or ii < 0 or jj >= len(zs) or ii >= len(xs):
                        break
                    h = H[jj, ii]
                    if np.isnan(h):
                        break
                    dh = h - last
                    if dh < -0.05 or dh > 0.8 * step * 1.6:
                        break
                    k += 1
                    last = h
                    if k > 80:
                        break
                n = k - 1
                if n < run_cells:
                    continue
                rise = last - h0
                run = n * step
                slope = rise / run
                if rise >= args.min_rise and 0.35 <= slope <= 0.85:
                    cands.append((rise, run, slope, xs[i], zs[j], xs[i + di * n], zs[j + dj * n], h0, last))
    # keep the best per neighbourhood
    cands.sort(key=lambda c: -c[0])
    kept = []
    for c in cands:
        if all(math.hypot(c[3] - k[3], c[4] - k[4]) > 4.0 for k in kept):
            kept.append(c)
        if len(kept) >= 25:
            break
    print("%d stair-like runs; best %d distinct:" % (len(cands), len(kept)))
    for rise, run, slope, x0, z0, x1, z1, y0, y1 in kept:
        heading = math.degrees(math.atan2(x1 - x0, z1 - z0)) % 360
        print("  bottom (%.1f, %.1f) y=%.2f -> top (%.1f, %.1f) y=%.2f  rise %.2f m over %.1f m (slope %.2f) heading %.0f deg" % (
            x0, z0, y0, x1, z1, y1, rise, run, slope, heading))


if __name__ == "__main__":
    main()
