#!/usr/bin/env python3
"""Export a map's keyframes as a Gaussian-splatting dataset: images, HUD/weapon masks, intrinsics, world-to-camera
matrices in the OpenCV convention (x right, y down, z forward), and an initial point cloud from the triangulated SIFT
landmarks placed with the chosen poses.  Written as one npz plus the resized images.

  python3 splat_dataset.py --map kr5_redo2 --maps-dir /mnt/d/maps --poses burst_poses_fit.npy --width 640 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import cv2

import carto_geom as G
import plane_model as PM
from stereo_points import rot_world_to_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--poses", default="burst_poses.npy")
    ap.add_argument("--width", type=int, default=640); ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--gun-grow", type=int, default=16)
    ap.add_argument("--frames", default=None, help="a:b stream-frame range: export every stream frame in it (poses from --frame-poses, depth from DepthAnything run here) instead of the keyframes")
    ap.add_argument("--stream-dir", default=None); ap.add_argument("--frame-poses", default="odometry_fit.json"); ap.add_argument("--frame-step", type=int, default=1)
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map; out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md)
    P = np.load(md / a.poses)
    im0 = cv2.imread(str(md / "frames" / "burst_0000" / "f00.jpg")); H0, W0 = im0.shape[:2]; W = a.width; H = int(round(H0 * W / W0))
    K = G.intrinsics(G.focal_from_fov(a.fov, W), W, H)
    masks = G.load_screen_masks(md / "masks.npz", (H, W)); masked = np.zeros((H, W), bool) if masks is None else masks["any"].copy()
    masked[int(0.68 * H):int(0.76 * H), int(0.44 * W):int(0.56 * W)] = True
    from floor_odometry import Odometer
    valid = ~Odometer.widen_mask(masked, int(round(a.gun_grow * W / 1280)))
    cv2.imwrite(str(out / "mask.png"), (valid * 255).astype(np.uint8))
    viewmats = []; names = []; cams = []
    if a.frames:
        export_stream(a, md, out, W, H, K, cam_h); return
    # OpenCV camera: columns of R_cw are the camera axes in the world (plane_model.cam_to_world); world->cam is its transpose
    for b in range(len(P)):
        f = md / "frames" / f"burst_{b:04d}" / "f00.jpg"
        if not f.exists():
            continue
        im = cv2.imread(str(f)); im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        name = f"kf_{b:04d}.jpg"; cv2.imwrite(str(out / "images" / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        Rcw = np.stack([PM.cam_to_world(e, float(P[b, 3]), float(P[b, 4])) for e in np.eye(3)], 1); C = np.array([P[b, 0], cam_h + P[b, 1], P[b, 2]])
        Rwc = Rcw.T; t = -Rwc @ C
        M = np.eye(4); M[:3, :3] = Rwc; M[:3, 3] = t
        viewmats.append(M); names.append(name); cams.append(C)
    viewmats = np.array(viewmats); cams = np.array(cams)
    # depth supervision: each keyframe's DepthAnything depth, reconciled across keyframes when recon_depth.py has run, metric through the floor fit
    depths = np.full((len(names), H, W), np.nan, np.float16)
    for k, name in enumerate(names):
        b = int(name[3:7]); dz = md / "frames" / f"burst_{b:04d}" / "depth.npz"
        raw = cv2.resize(G.apply_da_recon(md, b, np.load(dz)["da_raw"].astype(np.float32)), (W, H), interpolation=cv2.INTER_AREA)
        fit = G.fit_floor_disparity(raw, K, cam_h=cam_h, step=4, pitch=float(P[b, 4]), min_pts=100)
        if fit is None:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            z = fit["a"] / (raw - fit["b"])
        z[(z < 0.3) | (z > 60) | ~np.isfinite(z)] = np.nan; depths[k] = z.astype(np.float16)
    np.save(out / "depths.npy", depths); print(f"depth maps: {int(np.isfinite(depths[:, ::8, ::8]).any(axis=(1, 2)).sum())} of {len(names)} keyframes have one")
    # initial points: the keyframes' triangulated SIFT points in the world under these poses
    pts = []; cols = []
    for b, name in zip(range(len(P)), names):
        sp = md / "frames" / f"burst_{b:04d}" / "stereo.npz"
        if not sp.exists():
            continue
        z = np.load(sp); xc = z["xc"].astype(np.float64)
        if len(xc) == 0:
            continue
        R = rot_world_to_cam(float(P[b, 3]), float(P[b, 4])); C = np.array([P[b, 0], cam_h + P[b, 1], P[b, 2]])
        X = C + xc @ R; ok = (xc[:, 2] > 0.5) & (xc[:, 2] < 40)
        im = cv2.imread(str(out / "images" / name)); uv = z["uv"]; sc = W / 1280.0 if uv[:, 0].max() > W else 1.0
        u = np.clip((uv[:, 0] * sc).astype(int), 0, W - 1); v = np.clip((uv[:, 1] * sc).astype(int), 0, H - 1)
        pts.append(X[ok]); cols.append(im[v[ok], u[ok], ::-1])
    pts = np.vstack(pts); cols = np.vstack(cols)
    np.savez(out / "dataset.npz", K=K, width=W, height=H, viewmats=viewmats, names=np.array(names), cams=cams, points=pts.astype(np.float32), point_colors=cols.astype(np.uint8), cam_h=cam_h)
    print(f"{len(names)} keyframes at {W}x{H}, {len(pts):,} initial points (x {pts[:, 0].min():.0f}..{pts[:, 0].max():.0f}, y {pts[:, 1].min():.1f}..{pts[:, 1].max():.1f}, z {pts[:, 2].min():.0f}..{pts[:, 2].max():.0f}) -> {out}")


def export_stream(a, md, out, W, H, K, cam_h):
    """Every stream frame in --frames: image, pose from the per-frame path, DepthAnything depth computed here."""
    import stream_map as SM
    from stereo_points import rot_world_to_cam
    lo, hi = (int(v) for v in a.frames.split(":")); fp = json.loads((md / a.frame_poses).read_text()); by = {int(s): i for i, s in enumerate(fp["stream_frame"])}
    da = SM.DA(); P = np.load(md / "burst_poses.npy"); odo = json.loads((md / "odometry.json").read_text()); kf_sf = [odo["stream_frame"][i] for i in odo["keyframes"]]
    viewmats = []; names = []; cams = []; depths = []
    for fr in range(lo, hi + 1, a.frame_step):
        if fr not in by:
            continue
        i = by[fr]; f = Path(a.stream_dir) / f"s{fr:06d}.jpg"; im = cv2.imread(str(f))
        if im is None:
            continue
        small = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); name = f"fr_{fr:06d}.jpg"; cv2.imwrite(str(out / "images" / name), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        yaw, pitch = float(fp["yaw"][i]), float(fp["pitch"][i])
        Rcw = np.stack([PM.cam_to_world(e, yaw, pitch) for e in np.eye(3)], 1); C = np.array([fp["x"][i], cam_h + fp["y"][i], fp["z"][i]])
        M = np.eye(4); M[:3, :3] = Rcw.T; M[:3, 3] = -Rcw.T @ C; viewmats.append(M); names.append(name); cams.append(C)
        raw = cv2.resize(da.raw(small), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        fit = G.fit_floor_disparity(raw, K, cam_h=cam_h, step=4, pitch=pitch, min_pts=100)
        z = np.full((H, W), np.nan, np.float32)
        if fit is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                z = fit["a"] / (raw - fit["b"])
            z[(z < 0.3) | (z > 60) | ~np.isfinite(z)] = np.nan
        depths.append(z.astype(np.float16))
    cams = np.array(cams)
    # seeds: the SIFT points of the keyframes inside the range, placed with the keyframe poses
    pts = []; cols = []
    for b, sfb in enumerate(kf_sf):
        if not (lo <= sfb <= hi):
            continue
        sp = md / "frames" / f"burst_{b:04d}" / "stereo.npz"
        if not sp.exists():
            continue
        z = np.load(sp); xc = z["xc"].astype(np.float64)
        if len(xc) == 0:
            continue
        R = rot_world_to_cam(float(P[b, 3]), float(P[b, 4])); Cb = np.array([P[b, 0], cam_h + P[b, 1], P[b, 2]]); X = Cb + xc @ R; ok = (xc[:, 2] > 0.5) & (xc[:, 2] < 40)
        pts.append(X[ok]); cols.append(np.full((ok.sum(), 3), 128, np.uint8))
    pts = np.vstack(pts) if pts else np.zeros((0, 3)); cols = np.vstack(cols) if cols else np.zeros((0, 3), np.uint8)
    np.savez(out / "dataset.npz", K=K, width=W, height=H, viewmats=np.array(viewmats), names=np.array(names), cams=cams, points=pts.astype(np.float32), point_colors=cols, cam_h=cam_h)
    np.save(out / "depths.npy", np.stack(depths))
    print(f"{len(names)} stream frames {lo}..{hi} at {W}x{H}, {len(pts):,} seed points, depth for {int(np.isfinite(np.stack(depths)[:, ::8, ::8]).any(axis=(1, 2)).sum())} frames -> {out}")


if __name__ == "__main__":
    main()
