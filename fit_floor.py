#!/usr/bin/env python3
"""Offline floor fit for a passive Mei Cartographer capture.

Re-runs the v-disparity floor test on the saved per-burst clouds:
for a level camera at height h, every floor point satisfies
    z_forward * tan(angle below horizon) = h
so inverse depth is a straight line in the image row.  Each burst's
points are put back into its camera frame (yaw AND pitch from
burst_poses) and that line is fitted robustly: its inliers are the floor,
its slope gives the effective camera height c (c / h = depth-scale
error) and its intercept re-measures the camera pitch.

Writes next to the burst files:
    floor_clouds.npy / floor_offsets.npy   floor points per burst
    burst_floor.json                       per-burst fit stats
render_map.py picks these up and paints confirmed floor cells.

Only valid for captures made with the Y-up / z-depth convention
(mei_cartographer after the 2026-10-21 fixes).  Older maps have no
usable floor in them at all.

Usage:
    python fit_floor.py --map kingsrow [--maps-dir maps] [--cam-h 1.6]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import carto_geom as G

CAMERA_H = 1.6


def burst_local(pts: np.ndarray, pose, cam_h: float) -> tuple:
    """World (Y-up) points of one burst → camera-frame (tan_v, z_depth, keep).

    pose = [x, y, z, yaw] or [x, y, z, yaw, pitch] (pitch up positive).
    tan_v is the raw image-row tangent (positive below the image centre),
    z_depth the distance along the optical axis."""
    x, y, z, yaw = [float(v) for v in pose[:4]]
    pitch = float(pose[4]) if len(pose) > 4 else 0.0
    dx = pts[:, 0] - x
    dz = pts[:, 2] - z
    dy = pts[:, 1] - (cam_h + y)             # + = above eye level
    s, c = math.sin(yaw), math.cos(yaw)
    zh = dx * s + dz * c                     # horizontal forward
    cp, sp = math.cos(pitch), math.sin(pitch)
    y_c = dy * cp - zh * sp                  # camera-up
    z_c = dy * sp + zh * cp                  # optical-axis depth
    keep = z_c > 0.3
    tan_v = np.where(keep, -y_c / np.where(keep, z_c, 1.0), np.nan)   # + = below centre
    return tan_v, z_c, keep, pitch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map",      default="kingsrow")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--cam-h",    type=float, default=CAMERA_H,
                    help="camera (eye) height above the floor in metres")
    ap.add_argument("--min-angle", type=float, default=8.0,
                    help="ignore rays closer than this to the horizon (deg)")
    args = ap.parse_args()
    cam_h = args.cam_h

    md = Path(args.maps_dir) / args.map
    for f in ("burst_clouds.npy", "burst_offsets.npy", "burst_poses.npy"):
        if not (md / f).exists():
            raise SystemExit(f"{md / f} not found — capture a passive session first")
    clouds = np.load(md / "burst_clouds.npy")
    off    = np.load(md / "burst_offsets.npy")
    poses  = np.load(md / "burst_poses.npy")
    N = len(off) - 1
    print(f"{N} bursts, {len(clouds):,} points")

    floor_list, stats = [], []
    tan_min = math.tan(math.radians(args.min_angle))
    print(" burst    n_pts  floor%   c (m)   scale   pitch  pitch_fit")
    for b in range(N):
        pts = clouds[off[b]:off[b + 1]]
        tan_v, zc, keep, pitch = burst_local(pts, poses[b], cam_h)
        tan_eff = tan_v * math.cos(pitch) - math.sin(pitch)
        cand = keep & (tan_eff > tan_min)
        res = (G.fit_floor_line_metric(tan_v[cand], zc[cand], cam_h, pitch)
               if cand.sum() >= 50 else None)
        if res is None:
            floor_list.append(np.empty((0, 3), np.float32))
            stats.append({"burst": b, "n": int(len(pts)), "pitch": pitch, "floor": None})
            print(f"  {b:4d} {len(pts):8d}     --                    {math.degrees(pitch):+5.1f}")
            continue
        inl = np.zeros(len(pts), bool)
        inl[np.flatnonzero(cand)[res["inlier"]]] = True
        floor_list.append(pts[inl].astype(np.float32))
        pe = res["pitch_est"]
        stats.append({"burst": b, "n": int(len(pts)), "pitch": pitch, "floor": {
            "c": res["c"], "scale": res["scale"], "frac": res["frac"], "n": res["n"],
            "pitch_est": pe}})
        print(f"  {b:4d} {len(pts):8d}  {res['frac']*100:5.0f}%  {res['c']:6.2f}  {res['scale']:6.2f}  "
              f"{math.degrees(pitch):+5.1f}  {('%+5.1f' % math.degrees(pe)) if pe is not None else '   --'}")

    offs = np.zeros(N + 1, dtype=np.int64)
    for k, c in enumerate(floor_list):
        offs[k + 1] = offs[k] + len(c)
    flat = (np.concatenate(floor_list) if offs[-1] else np.empty((0, 3), np.float32))
    np.save(md / "floor_clouds.npy", flat)
    np.save(md / "floor_offsets.npy", offs)
    (md / "burst_floor.json").write_text(json.dumps(stats, indent=1))
    n_ok = sum(1 for s in stats if s["floor"])
    cs = [s["floor"]["c"] for s in stats if s["floor"]]
    print(f"\nfloor found in {n_ok}/{N} bursts, {len(flat):,} floor points"
          + (f", median effective camera height {np.median(cs):.2f} m" if cs else ""))
    print(f"saved → {md / 'floor_clouds.npy'}, burst_floor.json")


if __name__ == "__main__":
    main()
