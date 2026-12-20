"""Dense metric depth for a keyframe from the stream frames around it: stereo with the alignment we have.

For each neighbouring frame (both sides of the keyframe, baselines 0.6-3.5 m):
  - the rotation between the two is the mouse's, exact;
  - the direction of travel comes from the images (flow_direction: the epipole of the dense flow,
    half a pixel of residual), not from the odometry's recorded step, which is 3-5 degrees off;
  - the dense DIS flow between the rotation-aligned frames is projected onto the epipolar lines and
    triangulated at unit baseline;
  - the baseline's length is set so the floor pixels triangulate at the camera's height above the
    floor (the floor odometer's own anchor); a pair whose floor-derived baseline disagrees with the
    odometry's by more than 20 percent is a failed match (forward pairs on repetitive ground alias
    confidently, and the forward-backward check does not catch it) and is dropped.
A pixel's depth is the median over the surviving pairs, kept only where at least two pairs agree
within 15 percent.  DepthAnything takes no part here; it goes on segmenting.

Measured on kr5 (night street, 6 fps): backward pairs agree with the sparse SIFT depths to about
10 percent; forward pairs on cobbles triangulated the floor 3 m underground until the floor anchor
exposed them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import cv2

import carto_geom as G
import plane_model as PM
from floor_odometry import Odometer
from flow_direction import FlowDirection
from stereo_points import rot_world_to_cam


class DenseStereo:
    def __init__(self, md, stream_dir, cam_h=1.3172, fov=103.0, width=480, speed=5.5):
        self.md = Path(md); self.stream = Path(stream_dir); self.cam_h = float(cam_h); self.Wo = int(width); self.speed = speed
        odo = json.loads((self.md / "odometry.json").read_text())
        self.kf = odo["keyframes"]; self.sf = odo["stream_frame"]; self.by = {int(s): i for i, s in enumerate(self.sf)}
        self.fx = np.array(odo["x"]); self.fy = np.array(odo["y"]); self.fz = np.array(odo["z"]); self.fyaw = np.array(odo["yaw"]); self.fpitch = np.array(odo["pitch"])
        self.P = np.load(self.md / "burst_poses.npy")
        g = self.gray(self.md / "frames" / "burst_0000" / "f00.jpg"); self.Ho = g.shape[0]
        self.K = G.intrinsics(G.focal_from_fov(fov, self.Wo), self.Wo, self.Ho); self.Ki = np.linalg.inv(self.K)
        masks = G.load_screen_masks(self.md / "masks.npz", (self.Ho, self.Wo))
        masked = np.zeros((self.Ho, self.Wo), bool) if masks is None else masks["any"].copy()
        masked[int(0.68 * self.Ho):int(0.76 * self.Ho), int(0.44 * self.Wo):int(0.56 * self.Wo)] = True
        self.valid = ~Odometer.widen_mask(masked, int(round(16 * self.Wo / 1280)))
        self.odo = Odometer(self.K, G.CAMERA_H_DEFAULT, self.valid, tile=18)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow = FlowDirection(self.K, self.valid)
        self.vv, self.uu = np.mgrid[0:self.Ho, 0:self.Wo].astype(np.float32)
        self.rays = np.stack([self.uu, self.vv, np.ones_like(self.uu)], -1).reshape(-1, 3).astype(np.float64) @ self.Ki.T
        self.valid8 = self.valid.astype(np.uint8)

    def gray(self, path):
        im = cv2.imread(str(path))
        if im is None:
            return None
        H0, W0 = im.shape[:2]; Ho = int(round(H0 * self.Wo / W0))
        return cv2.cvtColor(cv2.resize(im, (self.Wo, Ho), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    @staticmethod
    def R_cw(yaw, pitch):
        return np.stack([PM.cam_to_world(e, yaw, pitch) for e in np.eye(3)], 1)      # columns: the camera axes in the world

    def cam_pose(self, x, yf, z, yaw, pitch):
        return self.R_cw(yaw, pitch), np.array([x, self.cam_h + yf, z])

    def depth_unit(self, gk, Rk, gj, Rj, t_unit):
        """Depth of every keyframe pixel from the flow to one neighbour, for a unit baseline along t_unit
        (the neighbour's position in the keyframe's camera frame).  nan where the match is unusable."""
        K, Ki, Wo, Ho = self.K, self.Ki, self.Wo, self.Ho
        Hrot = K @ (Rk.T @ Rj) @ Ki
        gj2 = cv2.warpPerspective(gj, Hrot, (Wo, Ho), flags=cv2.INTER_LINEAR)
        cover = cv2.warpPerspective(np.full_like(gj, 255), Hrot, (Wo, Ho), flags=cv2.INTER_NEAREST) > 0
        f = self.dis.calc(gk, gj2, None); b = self.dis.calc(gj2, gk, None)
        px = self.uu + f[..., 0]; py = self.vv + f[..., 1]
        bx = cv2.remap(b[..., 0], px, py, cv2.INTER_LINEAR); by = cv2.remap(b[..., 1], px, py, cv2.INTER_LINEAR)
        fb = np.hypot(f[..., 0] + bx, f[..., 1] + by)
        e = K @ t_unit
        dx = f[..., 0].astype(np.float64); dy = f[..., 1].astype(np.float64)
        rx = e[2] * px - e[0]; ry = e[2] * py - e[1]                      # p' ~ Z p - e  ->  Z (p' - p) = e_z p' - e_xy
        den = dx * dx + dy * dy
        Z = (dx * rx + dy * ry) / np.maximum(den, 1e-9); par = np.sqrt(den)
        cross = np.abs(dx * ry - dy * rx) / np.maximum(np.hypot(rx, ry), 1e-9)   # the flow's component across its epipolar line
        ok = self.valid & cover & (fb < 1.0 + 0.1 * par) & (par > 2.0) & (Z > 0.1) & (cross < 1.0 + 0.1 * par)
        ok &= cv2.remap(self.valid8, px, py, cv2.INTER_NEAREST) > 0
        return np.where(ok, Z, np.nan), par

    def keyframe(self, b, max_pairs=6, log=None):
        """Dense depth for keyframe b: dict(Z (Ho, Wo) metres, n (pairs agreeing per pixel), pairs=[(frame, baseline, how)])
        or None when fewer than two pairs survive."""
        P = self.P; cam_h = self.cam_h
        Rk, Ck = self.cam_pose(*P[b][:5]); Rk_wc = rot_world_to_cam(float(P[b, 3]), float(P[b, 4]))
        gk = self.gray(self.md / "frames" / f"burst_{b:04d}" / "f00.jpg")
        if gk is None:
            return None
        fr = int(self.sf[self.kf[b]])
        frs = self.odo.floor_rows(float(P[b, 4]))
        fmask = (np.broadcast_to(np.asarray(frs).reshape(-1)[:, None], (self.Ho, self.Wo)) if np.ndim(frs) == 1 else frs) & self.valid
        Zs = []; pairs = []; used_pos = []; sides = []
        fwd_w = np.array([math.sin(float(P[b, 3])), 0.0, math.cos(float(P[b, 3]))])
        for dj in (-2, 2, -3, 3, -1, 1, -4, 4, -6, 6, -8, 8):
            if len(Zs) >= max_pairs:
                break
            j = fr + dj
            if j not in self.by:
                continue
            i = self.by[j]
            Rj, Cj = self.cam_pose(self.fx[i], self.fy[i], self.fz[i], self.fyaw[i], self.fpitch[i])
            t_odo = Rk.T @ (Cj - Ck); base_odo = float(np.linalg.norm(t_odo))
            if base_odo < 0.6 or base_odo > 3.5:
                continue
            if any(np.linalg.norm(Cj - used) < 0.3 for used in used_pos):
                continue                                                 # the walker stood still: the same viewpoint again would agree with itself
            gj = self.gray(self.stream / f"s{j:06d}.jpg")
            if gj is None:
                continue
            r = self.flow.solve(gk, gj, Rk_wc, rot_world_to_cam(float(self.fyaw[i]), float(self.fpitch[i])))
            if r is None or r["inl"] < 0.6 or r["d_med"] > 3.0:
                continue
            t_unit = Rk.T @ r["t"]
            if t_unit @ t_odo < 0:
                t_unit = -t_unit                                         # the flow's sense is the travel sense; the neighbour may be behind
            Z1, par = self.depth_unit(gk, Rk, gj, Rj, t_unit)
            hy = ((self.rays * Z1.reshape(-1)[:, None]) @ Rk.T)[:, 1].reshape(self.Ho, self.Wo)   # height above the camera at unit baseline
            fl = fmask & np.isfinite(Z1) & (hy < 0)
            if fl.sum() >= 300:
                s = -cam_h / float(np.median(hy[fl]))                    # the baseline that puts the floor at the camera's height
                if abs(s - base_odo) > 0.2 * base_odo:
                    continue                                             # the match is wrong somewhere: a forward pair on repetitive ground
                how = "floor"
            else:
                if r["inl"] < 0.85:
                    continue                                             # no floor to check against and the flow not clean enough to trust blind
                s = base_odo; how = "odometry"
            Zs.append(Z1 * s); pairs.append((j, round(s, 2), how)); used_pos.append(Cj); sides.append(1 if float((Cj - Ck) @ fwd_w) > 0 else -1)
        sides = np.array(sides)
        if len(Zs) < 2 or not ((sides > 0).any() and (sides < 0).any()):
            return None                                                  # agreement must cross the keyframe: a pair ahead and a pair behind fail in different ways
        Zarr = np.stack(Zs); fin = np.isfinite(Zarr); cnt = fin.sum(0)
        with np.errstate(invalid="ignore"):
            zmin = np.nanmin(Zarr, 0); zmax = np.nanmax(Zarr, 0)
            Zm = np.nanmedian(Zarr, 0)
        both = fin[sides > 0].any(0) & fin[sides < 0].any(0)
        agree = both & (cnt >= 2) & (zmax / np.maximum(zmin, 1e-6) < 1.15)
        Zm[~agree] = np.nan
        if log:
            log(f"  keyframe {b}: {len(pairs)} pairs {pairs}, {int(agree.sum()):,} pixels agree")
        return dict(Z=Zm.astype(np.float32), n=cnt.astype(np.uint8) * agree, pairs=pairs)


def write_keyframe(ds: DenseStereo, b, log=None):
    out = ds.md / "frames" / f"burst_{b:04d}" / "stereo_dense.npz"
    r = ds.keyframe(b, log=log)
    if r is None:
        if out.exists():
            out.unlink()
        return 0
    np.savez_compressed(out, Z=r["Z"], n=r["n"], pairs=np.array([f"{p[0]}:{p[1]}:{p[2]}" for p in r["pairs"]]), width=np.int32(ds.Wo))
    return int((r["n"] > 0).sum())


def load_dense_points(md, b, work_w, work_h, step=2):
    """The dense depth as camera-frame points with pixel positions on a (work_h, work_w) grid, for plane_model's
    stereo fit: dict(xc, u, v) or None.  Every step-th pixel, to keep the counts in the thousands."""
    p = Path(md) / "frames" / f"burst_{b:04d}" / "stereo_dense.npz"
    if not p.exists():
        return None
    z = np.load(p); Z = z["Z"].astype(np.float64); Ho, Wo = Z.shape
    K = G.intrinsics(G.focal_from_fov(103.0, Wo), Wo, Ho); Ki = np.linalg.inv(K)
    vv, uu = np.mgrid[0:Ho:step, 0:Wo:step]
    Zs = Z[::step, ::step]; ok = np.isfinite(Zs)
    if ok.sum() < 50:
        return None
    rays = np.stack([uu[ok], vv[ok], np.ones(ok.sum())], -1).astype(np.float64) @ Ki.T
    xc = rays * Zs[ok][:, None]
    u = np.clip((uu[ok] * work_w / Wo).astype(int), 0, work_w - 1); v = np.clip((vv[ok] * work_h / Ho).astype(int), 0, work_h - 1)
    return dict(xc=xc, u=u, v=v)


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser(description="dense metric depth for every keyframe of a map, from the stream frames around it")
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--stream", required=True, help="stream dir with sNNNNNN.jpg")
    ap.add_argument("--cam-h", type=float, default=1.3172); ap.add_argument("--bursts", default=None, help="a:b range, default all")
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map; ds = DenseStereo(md, a.stream, cam_h=a.cam_h)
    n_b = len(ds.P); lo, hi = (0, n_b) if a.bursts is None else (int(a.bursts.split(":")[0]), int(a.bursts.split(":")[1]))
    t0 = time.time(); done = 0; px = []
    for b in range(lo, min(hi, n_b)):
        n = write_keyframe(ds, b)
        if n:
            done += 1; px.append(n)
        if (b + 1) % 25 == 0:
            print(f"  {b + 1}/{n_b} keyframes, {done} with dense depth, median {np.median(px) if px else 0:,.0f} agreeing pixels, {time.time() - t0:.0f}s", flush=True)
    print(f"dense stereo: {done} of {min(hi, n_b) - lo} keyframes have depth; agreeing pixels median {np.median(px) if px else 0:,.0f}, p10 {np.percentile(px, 10) if px else 0:,.0f}; {time.time() - t0:.0f}s")
