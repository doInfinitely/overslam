#!/usr/bin/env python3
"""Build (or rebuild) plane_model's per-keyframe cache for a map, several keyframes at a
time.  One keyframe takes 15-40 s on one core; a 90-keyframe map takes 35 min in a single
process and a few minutes here.  Run it after anything that changes the cache signature
(new plane_model settings, stereo_points.py having moved the points), then plane_model.py
for the merge, which will find everything cached.

  py -3.12 rebuild_cache.py --map kingsrow3_stream --maps-dir D:\\maps            # all keyframes whose cache is stale
  py -3.12 rebuild_cache.py --map kingsrow3_stream --maps-dir D:\\maps --procs 6 --force
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _one(job):
    md, b, pose, over = job
    import cv2
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    import plane_model as PM
    args = PM.default_args(**over)
    t0 = time.time()
    try:
        r = PM.burst_planes(Path(md), b, pose, args, log=lambda s: None)
        return b, (len(r["planes"]) if r is not None else 0), time.time() - t0, None
    except SystemExit as e:
        return b, 0, time.time() - t0, f"skipped ({e})"
    except Exception as e:
        return b, 0, time.time() - t0, repr(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--force", action="store_true", help="rebuild every keyframe, cached or not")
    ap.add_argument("--poses", default=None, help="poses file name in the map dir (plane_model's --poses)")
    ap.add_argument("--bursts", default=None, help="a:b keyframe range to build (two machines can split a map)")
    ap.add_argument("--splat-depth", action="store_true", help="plane_model --splat-depth, with the sheets placed by that depth alone (no stereo, dense, contact or vanishing-point placement)")
    args = ap.parse_args()
    import carto_geom as G
    import plane_model as PM
    md = Path(args.maps_dir) / args.map
    cam_h = args.cam_h if args.cam_h is not None else G.camera_height(md)
    over = dict(cam_h=cam_h, fov=args.fov, rebuild=args.force)
    if args.poses:
        over["poses"] = args.poses
    if args.splat_depth:
        over.update(splat_depth=True, no_stereo=True, no_dense=True, no_contact=True, no_lines=True)
    pm_args = PM.default_args(**over)
    poses, _, pf = PM.load_poses_scales(md, pm_args)
    ks = sorted(int(p.name[6:]) for p in (md / "frames").glob("burst_*") if (p / "depth.npz").exists() and int(p.name[6:]) < len(poses))
    if args.bursts:
        lo_, hi_ = (int(v) for v in args.bursts.split(":")); ks = [k for k in ks if lo_ <= k < hi_]
    todo = [k for k in ks if args.force or not PM.cache_hit(md, k, pm_args)]
    print(f"{len(ks)} keyframes, {len(todo)} to build, {args.procs} processes, camera {cam_h:.2f} m, poses from {pf.name}", flush=True)
    if not todo:
        return
    t0 = time.time(); n = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs) as pool:
        for b, n_pl, dt, err in pool.imap_unordered(_one, [(str(md), k, poses[k], over) for k in todo]):
            n += 1
            print(f"  keyframe {b}: {n_pl} planes in {dt:.0f}s" + (f"  {err}" if err else "") + f"   ({n}/{len(todo)}, {time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {md / 'planes_cache'}; now: plane_model.py --map {args.map} --maps-dir {args.maps_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
