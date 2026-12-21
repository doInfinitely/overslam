#!/usr/bin/env python3
"""Free-space cull of a finished world: a tile that other keyframes looked THROUGH is removed.

plane_model's closer_view_veto only counts a witness ray where that keyframe fitted a sheet, so a view into open
street, sky or anything past --d-max proves nothing, and a slab hanging in the road survives every view that
looked straight through it.  Here the witness is the keyframe's whole depth map (DepthAnything, reconciled by
recon_depth.py when that has run, metric through the floor fit), with its fitted sheets where it has them.

For every tile and every other keyframe within 15 m that had it in view: the keyframe's depth along the ray lies
beyond the tile by more than --rel of the depth plus --abs -> it saw through the tile (a contradiction); within
--rel/--abs of it -> support; nearer -> the tile was hidden, no evidence.  A tile is culled when at least --votes
distinct viewpoints (cameras over 1 m apart) contradict it and they outnumber its supporters.  Surfaces left with
fewer than --min-tiles tiles go with them.

  python3 carve_world.py --map kr5_redo2 --maps-dir /mnt/d/maps --out /mnt/d/maps/kr5_redo2_cull

Measured on kr5_redo2: 31% of tiles culled (45% of wall tiles); the street reappears from inside; wall A's copies
narrow from 0.32 to 0.24 m of spread with no outward bias.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import cv2

import carto_geom as G
import plane_model as PM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--out", required=True, help="map folder to write (planes_world.npz + the small files)")
    ap.add_argument("--rel", type=float, default=0.15); ap.add_argument("--abs", type=float, default=0.3); ap.add_argument("--votes", type=int, default=2); ap.add_argument("--min-tiles", type=int, default=30)
    ap.add_argument("--reach", type=float, default=15.0); ap.add_argument("--cam-h", type=float, default=None); ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--da-weight", type=float, default=0.35, help="a witness pixel with no fitted sheet (DepthAnything alone) counts this much of a vote; a dark bus reads 3x too deep in some views")
    ap.add_argument("--votes-exact", type=float, default=3.0, help="weighted contradictions needed against a tile placed by contact or stereo (quality 2/3)")
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md)
    W = np.load(md / "planes_world.npz", allow_pickle=True); q = W["quads"].astype(np.float64); gid = W["gid"]; bur = W["burst"]; S = W["surfaces"]
    P = np.load(md / "burst_poses.npy"); cams = np.c_[P[:, 0], cam_h + P[:, 1], P[:, 2]]
    Wo, Ho = 320, 180; f = (Wo / 2) / math.tan(math.radians(a.fov) / 2); K = np.array([[f, 0, Wo / 2], [0, f, Ho / 2], [0, 0, 1]])
    def R_cw(yaw, pitch):
        return np.stack([PM.cam_to_world(e, yaw, pitch) for e in np.eye(3)], 1)
    cen = q.mean(1); n_t = len(cen)
    contra = np.zeros(n_t, np.float32); support = np.zeros(n_t, np.float32)
    last_cam = np.full((n_t, 3), np.nan)                           # the last contradicting camera, for the distinct-viewpoint rule
    distinct = np.zeros(n_t, np.int16)
    for b in range(len(P)):
        cache = md / "planes_cache" / f"burst_{b:04d}.npz"; dz = md / "frames" / f"burst_{b:04d}" / "depth.npz"
        if not dz.exists():
            continue
        depth = np.full((Ho, Wo), np.nan, np.float32); has_sheet = np.zeros((Ho, Wo), bool)
        if cache.exists():
            qc = np.load(cache, allow_pickle=True)["quads_cam"].astype(np.float64); zc = qc[:, :, 2].mean(1)
            u = qc[:, :, 0] / np.maximum(qc[:, :, 2], 1e-6) * f + Wo / 2; v = qc[:, :, 1] / np.maximum(qc[:, :, 2], 1e-6) * f + Ho / 2
            for i in np.argsort(-zc):
                if zc[i] > 0.2:
                    cv2.fillConvexPoly(depth, np.round(np.c_[u[i], v[i]]).astype(np.int32).reshape(-1, 1, 2), float(zc[i]))
            has_sheet = np.isfinite(depth)
        raw = cv2.resize(G.apply_da_recon(md, b, np.load(dz)["da_raw"].astype(np.float32)), (Wo, Ho), interpolation=cv2.INTER_AREA)
        fit = G.fit_floor_disparity(raw, K, cam_h=cam_h, step=4, pitch=float(P[b, 4]), min_pts=100)
        if fit is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                zda = fit["a"] / (raw - fit["b"])
            zda[(zda < 0.3) | (zda > 60) | ~np.isfinite(zda)] = np.nan
            depth = np.where(np.isfinite(depth), depth, zda).astype(np.float32)
        Rcw = R_cw(float(P[b, 3]), float(P[b, 4])); C = cams[b]
        idx = np.flatnonzero((np.linalg.norm(cen - C, axis=1) < a.reach) & (bur != b))
        if len(idx) == 0:
            continue
        Xc = (cen[idx] - C) @ Rcw; z = Xc[:, 2]; ok = z > 0.5
        uu = Xc[:, 0] / np.where(ok, z, 1) * f + Wo / 2; vv = Xc[:, 1] / np.where(ok, z, 1) * f + Ho / 2
        ok &= (uu >= 1) & (uu < Wo - 1) & (vv >= 1) & (vv < Ho - 1)
        if not ok.any():
            continue
        pr, pc = np.round(vv[ok]).astype(int), np.round(uu[ok]).astype(int)
        zs = depth[pr, pc]; fin = np.isfinite(zs); ii = idx[ok]; zk = z[ok]
        wgt = np.where(has_sheet[pr, pc], 1.0, a.da_weight).astype(np.float32)        # a fitted sheet is evidence; a bare depth pixel is a guess
        through = fin & (zs > zk * (1 + a.rel) + a.abs); at = fin & (np.abs(zs - zk) < a.rel * zk + a.abs)
        t_idx = ii[through]
        np.add.at(contra, t_idx, wgt[through]); np.add.at(support, ii[at], wgt[at])
        far = ~np.isfinite(last_cam[t_idx, 0]) | (np.linalg.norm(last_cam[t_idx] - C, axis=1) > 1.0)
        distinct[t_idx[far]] += 1; last_cam[t_idx[far]] = C
        if (b + 1) % 50 == 0:
            print(f"  {b + 1}/{len(P)} keyframes witnessed", flush=True)
    exact = S[gid, 7] >= 2
    need = np.where(exact, a.votes_exact, float(a.votes))
    cull = (distinct >= a.votes) & (contra >= need) & (contra > support)
    keep = ~cull
    # prune surfaces left with too little
    counts = np.bincount(gid[keep], minlength=len(S)); keep &= counts[gid] >= a.min_tiles
    up = np.abs(S[gid, 1]) < 0.5
    print(f"{n_t:,} tiles: culled {100 * (~keep).mean():.0f}% ({int((~keep).sum()):,}); walls {100 * (~keep[up]).mean():.0f}%, level {100 * (~keep[~up]).mean():.0f}%; surfaces {len(S)} -> {int((counts >= a.min_tiles).sum())}")
    # the world file: tiles kept, surfaces renumbered
    old_ids = np.flatnonzero(counts >= a.min_tiles); new_of = np.full(len(S), -1); new_of[old_ids] = np.arange(len(old_ids))
    outd = {k: W[k] for k in W.files}
    outd["quads"] = W["quads"][keep]; outd["cols"] = W["cols"][keep]; outd["gid"] = new_of[gid[keep]].astype(np.int32); outd["burst"] = W["burst"][keep]; outd["surfaces"] = S[old_ids]
    np.savez_compressed(out / "planes_world.npz", **outd)
    for name in ("burst_poses.npy", "calibration.json", "masks.npz", "floor_speed.json", "odometry.json", "odometry_fit.json", "burst_poses_fit.npy"):
        if (md / name).exists():
            shutil.copy(md / name, out / name)
    try:
        PM.topdown(out / "planes_topdown.png", outd["quads"], outd["gid"], outd["cams"], out.name)
    except Exception as e:
        print(f"  (no top-down: {e!r})")
    print(f"-> {out / 'planes_world.npz'}")


if __name__ == "__main__":
    main()
