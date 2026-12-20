"""Render a 4-view (N/E/S/W) peek from one or more pose-frame positions, standing on the
floor, into one PNG each — the quickest way to see where you are in the map.

    python peek.py --scene kingsrow.npz --at X Z [--at X Z ...] --out-dir /mnt/d/ow_assets/renders/peeks
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_render import Renderer, FloorQuery, fwd_map, log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--at", type=float, nargs=2, action="append", required=True, metavar=("X", "Z"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eye", type=float, default=1.32)
    ap.add_argument("--y-ref", type=float, default=2.0, help="map height the floor is expected near")
    ap.add_argument("--yaw0", type=float, default=0.0, help="first view's yaw (deg); the others are +90 each")
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--floor-y", type=float, default=None, help="force the floor height (map y) instead of searching")
    ap.add_argument("--tag", default="")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    R = Renderer(args.scene, args.width, args.height, 103.0, 512, 1.0, msaa=2)
    floor = FloorQuery(R.V, R.F)
    for (x, z) in args.at:
        zm = -z
        hs = floor.heights(x, zm)
        # the floor nearest the reference height (roofs and canopies sit above the street)
        y_floor = float(hs[np.argmin(np.abs(hs - args.y_ref))]) if len(hs) else args.y_ref
        if args.floor_y is not None:
            y_floor = args.floor_y
        eye = (x, y_floor + args.eye, zm)
        tiles = []
        for k in range(4):
            yaw = math.radians(args.yaw0 + 90 * k)
            img = R.render(eye, fwd_map(yaw, math.radians(args.pitch)))
            im = img[:, :, ::-1].copy()
            cv2.putText(im, "x=%.1f z=%.1f floor_y=%.2f yaw=%d" % (x, z, y_floor, (args.yaw0 + 90 * k) % 360), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(im)
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        name = os.path.join(args.out_dir, "peek%s_x%+.0f_z%+.0f.png" % (args.tag, x, z))
        cv2.imwrite(name, sheet)
        log("wrote", name, "floors under point:", [round(float(h), 2) for h in hs[:6]])


if __name__ == "__main__":
    main()
