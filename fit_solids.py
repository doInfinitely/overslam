#!/usr/bin/env python3
"""Rebuild the solid-object samples of a passive capture from its saved
frames (cartographer --save-frames writes maps/<map>/frames/burst_NNNN/
{fNN.jpg, depth.npz}).

For every burst whose depth map passes the floor test, the textured
pixels above the floor band and closer than --d-max are unprojected at
the burst pose and written to solid_clouds.npy / solid_offsets.npy (one
segment per burst, aligned with burst_poses.npy), the same files the
cartographer writes live.  render_ground.py turns them into boxes.

  python fit_solids.py --map kingsrow2
"""
from __future__ import annotations

import argparse
import sys
import glob
from pathlib import Path

import cv2
import numpy as np

# Windows pipes default to cp1252 and choke on arrows/superscripts in the
# progress lines; keep printing, replacing what the console cannot show.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import carto_geom as G

CAMERA_H = G.CAMERA_H_DEFAULT


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--fov", type=float, default=103.0, help="horizontal FOV used for the capture")
    ap.add_argument("--step", type=int, default=8, help="pixel step of the sample grid")
    ap.add_argument("--d-max", type=float, default=8.0, help="ignore samples further than this (m)")
    ap.add_argument("--tex", type=float, default=12.0, help="texture threshold (Sobel magnitude on the thumbnail)")
    ap.add_argument("--cam-h", type=float, default=CAMERA_H)
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    poses = np.load(md / "burst_poses.npy").astype(np.float64)
    if poses.shape[1] < 5:
        raise SystemExit("burst_poses.npy has no pitch column — recapture with the current cartographer")
    frames = md / "frames"
    if not frames.exists():
        raise SystemExit(f"{frames} not found — capture with --save-frames")
    K = None
    clouds = []
    n_fit = 0
    print(" burst  floor  samples")
    for b, pose in enumerate(poses):
        d = frames / f"burst_{b:04d}"
        npz = d / "depth.npz"
        jpgs = sorted(glob.glob(str(d / "f*.jpg")))
        sw = np.empty((0, 3), np.float32)
        tag = "  --  "
        if npz.exists() and jpgs:
            z = np.load(npz)
            depth = z["depth"].astype(np.float32)
            H, W = depth.shape
            if K is None:
                K = G.intrinsics(G.focal_from_fov(args.fov, W), W, H)
            ffit = G.fit_floor_metric(depth, K, args.cam_h, args.step, pitch=float(pose[4]))
            if ffit is not None:
                n_fit += 1
                gray = cv2.cvtColor(cv2.imread(jpgs[-1]), cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (W // args.step, H // args.step),
                                   interpolation=cv2.INTER_AREA)
                su, sv, sd = G.standing_samples(depth, small, K, float(pose[4]), args.cam_h,
                                                step=args.step, d_max=args.d_max,
                                                tex_thresh=args.tex)
                if len(su):
                    sw = G.unproject_uvd(su, sv, sd, K, float(pose[3]), float(pose[4]),
                                         (pose[0], args.cam_h + pose[1], pose[2])).astype(np.float32)
                tag = f"{ffit['frac']:.2f}  "
        clouds.append(sw)
        print(f"  {b:4d}  {tag}  {len(sw):6d}")
    off = np.zeros(len(clouds) + 1, dtype=np.int64)
    for k, c in enumerate(clouds):
        off[k + 1] = off[k] + len(c)
    flat = np.concatenate(clouds, axis=0) if off[-1] else np.empty((0, 3), np.float32)
    np.save(md / "solid_clouds.npy", flat)
    np.save(md / "solid_offsets.npy", off)
    print(f"{len(flat):,} standing samples from {n_fit} bursts with a floor fit → "
          f"{md / 'solid_clouds.npy'}  (next: python render_ground.py --map {args.map})")


if __name__ == "__main__":
    main()
