"""Geometry core for Mei Cartographer -- ported from reconstruct-scene.py
and continue-pose-vo.py into one importable module (the originals are
hyphenated scripts with main()).

Camera convention (same as the SLAM pipeline):
    P_cam = R(yaw,pitch) @ P_world + t          # R = world->cam, no roll
    cam_pos_world = -R.T @ t
    +X world = right, +Y = DOWN, +Z = forward/into-scene
Pixel:  u = fx * Xc/Zc + cx,   v = fy * Yc/Zc + cy

Pure numpy except flow_depth (cv2, lazy import) so the camera math is
testable anywhere; cv2 is only needed at Windows runtime.
"""
from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------

def R_no_roll(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rp @ Ry


def intrinsics(focal_px: float, W: int, H: int) -> np.ndarray:
    return np.array([[focal_px, 0, W / 2.0],
                     [0, focal_px, H / 2.0],
                     [0, 0, 1.0]])


def focal_from_fov(fov_deg: float, W: int) -> float:
    """Horizontal-FOV -> focal in px. OW2 default FOV is ~103 (hipfire)."""
    return (W / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def cam_pos(yaw, pitch, t) -> np.ndarray:
    return -R_no_roll(yaw, pitch).T @ np.asarray(t, float)


def project(world: np.ndarray, yaw, pitch, t, K):
    R = R_no_roll(yaw, pitch)
    pc = world @ R.T + t
    z = np.where(np.abs(pc[:, 2]) < 1e-3, 1e-3, pc[:, 2])
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    return np.stack([u, v], axis=-1), z


def relative_pose(yaw_a, pitch_a, t_a, yaw_b, pitch_b, t_b):
    Ra, Rb = R_no_roll(yaw_a, pitch_a), R_no_roll(yaw_b, pitch_b)
    R_rel = Rb @ Ra.T
    t_rel = np.asarray(t_b, float) - R_rel @ np.asarray(t_a, float)
    return R_rel, t_rel


# ---------------------------------------------------------------------
# Pose refinement (PnP, no roll) -- needs scipy
# ---------------------------------------------------------------------

def pnp_no_roll(world, image, K, init, max_nfev=80):
    from scipy.optimize import least_squares

    def resid(p):
        yaw, pitch, tx, ty, tz = p
        if tz < 0.02:
            return np.full(image.size, 1e3)
        proj, _ = project(world, yaw, pitch, np.array([tx, ty, tz]), K)
        return (proj - image).ravel()
    try:
        r = least_squares(resid, init, method="lm", max_nfev=max_nfev)
        return r.x, float(np.sqrt(np.mean(r.fun ** 2))), True
    except Exception:
        return np.asarray(init, float), float("inf"), False


# ---------------------------------------------------------------------
# Auto-calibration: measure mouse_rad_per_px and move_speed from
# live gameplay -- no hard-coded values required.
# ---------------------------------------------------------------------

def calibrate_mouse_rad(frames, mouse_dxs, K):
    """Estimate yaw_rad per mouse_px from consecutive frame pairs.

    Method: dominant horizontal optical-flow shift dx_flow on each pair
    relates to yaw change as:
        dx_flow ~ -focal_x * tan(dyaw) ~ -focal_x * dyaw   (small angle)
    so dyaw = -mean(dx_flow) / focal_x.
    We compare to the commanded mouse_dx to get the scale.

    frames    : list of BGR ndarray (grabbed while spinning)
    mouse_dxs : list of mouse delta-x values (one per inter-frame gap)
    K         : 3x3 camera matrix
    Returns mouse_rad_per_px or None if too noisy."""
    import cv2
    fx = K[0, 0]
    ratios = []
    for i in range(len(frames) - 1):
        if abs(mouse_dxs[i]) < 5:
            continue                             # skip nearly-still frames
        g1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None, 0.5, 3, 21, 3, 7, 1.5, 0)
        # Median horizontal flow (centre strip, avoids border effects)
        H, W = g1.shape
        strip = flow[H // 4:3 * H // 4, W // 8:7 * W // 8, 0]
        dx_flow = float(np.median(strip))
        # dyaw from flow; positive mouse_dx = look right = negative flow
        dyaw_flow = -dx_flow / fx
        dyaw_cmd  = mouse_dxs[i]                # in px (sign convention: right = +)
        ratios.append(dyaw_flow / dyaw_cmd)
    if len(ratios) < 3:
        return None
    med = float(np.median(ratios))
    std = float(np.std(ratios))
    if std / max(abs(med), 1e-9) > 0.3:         # too noisy
        return None
    return med


def calibrate_move_speed(frames_walk, depth_maps, dt):
    """Estimate move_speed (m/s) from a forward-walk segment.

    Method: successive depth maps give the scene translation via the
    change in the median near-depth (ground plane / walls in front).
    For a pure forward walk, near-depth increases by ~speed*dt per tick.

    Returns speed_m_s or None."""
    if len(depth_maps) < 2:
        return None
    deltas = []
    for i in range(len(depth_maps) - 1):
        d0 = depth_maps[i];   d1 = depth_maps[i + 1]
        ok0 = np.isfinite(d0) & (d0 > 0.3) & (d0 < 20)
        ok1 = np.isfinite(d1) & (d1 > 0.3) & (d1 < 20)
        if ok0.sum() < 100 or ok1.sum() < 100:
            continue
        m0 = float(np.percentile(d0[ok0], 20))   # near-depth (close objects)
        m1 = float(np.percentile(d1[ok1], 20))
        dd = m1 - m0                              # negative = moving closer
        if -5 < dd < 0:                           # sanity: moved <5m this tick
            deltas.append(-dd / dt)
    if len(deltas) < 3:
        return None
    return float(np.median(deltas))


# ---------------------------------------------------------------------
# Motion prior from COMMANDED inputs (the live advantage over the
# offline pipeline -- we know what we pressed)
# ---------------------------------------------------------------------

def predict_pose(prev, held_keys, mouse_dx, mouse_dy, dt, cfg):
    """Dead-reckon the next pose from the inputs we just issued.
    `prev` = (yaw, pitch, t). cfg has mouse_rad_per_px, move_speed (m/s),
    pitch_rad_per_px. Returns (yaw, pitch, t) -- a SEED for VO refine."""
    yaw, pitch, t = prev
    yaw = yaw + mouse_dx * cfg["mouse_rad_per_px"]
    pitch = float(np.clip(pitch + mouse_dy * cfg["pitch_rad_per_px"],
                          -1.4, 1.4))
    # Ground-plane move from WASD, in world frame, relative to yaw.
    fwd = (("w" in held_keys) - ("s" in held_keys))
    strafe = (("d" in held_keys) - ("a" in held_keys))
    if fwd or strafe:
        speed = cfg["move_speed"] * dt
        # world forward (yaw) on the X-Z ground plane (+Y is down)
        wx = math.sin(yaw) * fwd + math.cos(yaw) * strafe
        wz = math.cos(yaw) * fwd - math.sin(yaw) * strafe
        dpos = np.array([wx, 0.0, wz]) * speed
        cp = cam_pos(yaw, pitch, t) + dpos
        t = -R_no_roll(yaw, pitch) @ cp
    return yaw, pitch, np.asarray(t, float)


# ---------------------------------------------------------------------
# Depth: optical-flow triangulation (no depth model needed) + DA fuse
# ---------------------------------------------------------------------

def flow_depth(fa, fb, R_rel, t_rel, K, min_flow_px=1.5, max_depth=60.0):
    try:
        import cv2
    except Exception as e:
        raise RuntimeError(f"cv2 unavailable (Windows runtime only): {e}") from e
    H, W = fa.shape[:2]
    depth = np.full((H, W), np.nan, dtype=np.float32)
    if float(np.linalg.norm(t_rel)) < 1e-3:
        return depth
    g1 = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 21, 3, 7, 1.5, 0)
    ys = np.arange(H); xs = np.arange(W)
    U, V = np.meshgrid(xs, ys)
    U2 = U + flow[..., 0]; V2 = V + flow[..., 1]
    valid = ((U2 >= 0) & (U2 < W - 1) & (V2 >= 0) & (V2 < H - 1)
             & (np.hypot(flow[..., 0], flow[..., 1]) > min_flow_px))
    if valid.sum() < 100:
        return depth
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R_rel, t_rel.reshape(3, 1)])
    pts1 = np.vstack([U[valid].astype(np.float32), V[valid].astype(np.float32)])
    pts2 = np.vstack([U2[valid].astype(np.float32), V2[valid].astype(np.float32)])
    p4 = cv2.triangulatePoints(P1, P2, pts1, pts2)
    z = (p4[:3] / p4[3])[2]
    good = (z > 0.05) & (z < max_depth) & np.isfinite(z)
    z = np.where(good, z, np.nan)
    depth.reshape(-1)[(V[valid] * W + U[valid]).astype(np.int64)] = z.astype(np.float32)
    return depth


def fuse_da(flow_d, da_rel):
    """Scale DA relative-depth to the metric flow depth, fill flow holes."""
    ok = np.isfinite(flow_d) & np.isfinite(da_rel) & (da_rel > 1e-6)
    if int(ok.sum()) < 200:
        return flow_d.copy()
    s = float(np.median(flow_d[ok] / da_rel[ok]))
    out = flow_d.copy()
    fill = ~np.isfinite(out) & np.isfinite(da_rel)
    out[fill] = (da_rel * s)[fill]
    return out


# ---------------------------------------------------------------------
# Unproject depth -> world points (+ pixel uv for feature/colour lookup)
# ---------------------------------------------------------------------

def unproject(depth_m, yaw, pitch, t, K, step=8, z_min=0.2, z_max=50.0):
    H, W = depth_m.shape
    R = R_no_roll(yaw, pitch)
    cp = cam_pos(yaw, pitch, t)
    ys = np.arange(step // 2, H, step)
    xs = np.arange(step // 2, W, step)
    V, U = np.meshgrid(ys, xs, indexing="ij")
    D = depth_m[V, U]
    m = np.isfinite(D) & (D > z_min) & (D < z_max)
    u = U[m].astype(np.float32); v = V[m].astype(np.float32); d = D[m]
    x = (u - K[0, 2]) * d / K[0, 0]
    y = (v - K[1, 2]) * d / K[1, 1]
    P_cam = np.stack([x, y, d], axis=-1)
    P_world = P_cam @ R + cp                 # world = R.T@P_cam + cam_pos
    return P_world.astype(np.float32), np.stack([u, v], axis=-1)


# ---------------------------------------------------------------------
# Wall bootstrap (spawn ice wall -> initial pose + metric scale)
# ---------------------------------------------------------------------

def wall_world_corners(orientation, mei, ling, zhou):
    """Origin at wall front-face bottom-center, +X width, +Y down,
    +Z into wall. Returns TL, TR, BR, BL."""
    w = mei if orientation == "mei" else ling
    return np.array([[-w / 2, -zhou, 0.0], [+w / 2, -zhou, 0.0],
                     [+w / 2, 0, 0.0], [-w / 2, 0, 0.0]])


def da_to_metric(da_raw, scale: float, shift: float = 0.0,
                 d_min: float = 0.05, d_max: float = 80.0) -> np.ndarray:
    """Relative DepthAnything / MiDaS output → metric z-depth (metres).

    The relative models predict affine-invariant INVERSE depth (disparity):
        raw ≈ a / z + b        (larger = closer)
    so metric depth is   z = scale / (raw - shift)   with scale = a and
    shift = b.  `shift` is 0 for the global wall-height calibration; the
    floor fit (fit_floor_disparity) recovers both a and b per frame.
    Pixels whose depth falls outside [d_min, d_max] (sky, raw ≤ shift) are NaN.
    """
    raw = np.asarray(da_raw, dtype=np.float32)
    den = raw - shift
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(den > 1e-6, scale / den, np.nan).astype(np.float32)
    z[(z < d_min) | (z > d_max)] = np.nan
    return z


def detect_mei_wall_da_scale(frame_bgr, da_relative,
                              wall_height_m: float = 2.0):
    """Detect the Mei ice wall in `frame_bgr` by its blue HSV colour,
    find its pixel bounding box, then fit the DA scale so that the
    wall's pixel height maps to `wall_height_m` via the pinhole model.

    Returns da_scale (float) for da_to_metric(raw, da_scale), i.e. the
    constant a in  depth = a / raw,  or None if the wall isn't visible.
    The wall colour: hue 90-130 (cyan-blue), moderate-high S and V."""
    import cv2
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,
                       np.array([90, 50, 60], np.uint8),
                       np.array([130, 255, 255], np.uint8))
    # keep only the largest connected blue region
    nl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if nl < 2:
        return None
    best = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    area = stats[best, cv2.CC_STAT_AREA]
    if area < 2000:                        # too small, probably noise
        return None
    x0 = stats[best, cv2.CC_STAT_LEFT]
    y0 = stats[best, cv2.CC_STAT_TOP]
    h_px = stats[best, cv2.CC_STAT_HEIGHT]
    x1 = x0 + stats[best, cv2.CC_STAT_WIDTH]
    if h_px < 30:
        return None
    # median DA depth across the wall blob
    blob_mask = (lbl == best)
    da_vals = da_relative[blob_mask]
    da_vals = da_vals[np.isfinite(da_vals) & (da_vals > 1e-6)]
    if len(da_vals) < 100:
        return None
    da_med = float(np.median(da_vals))
    # DA raw is inverse depth: metric d = da_scale / da_med.  From pinhole:
    #   h_px = fy * wall_height_m / d   =>   d = fy * wall_height_m / h_px
    H, W = frame_bgr.shape[:2]
    fy = (H / 2.0) / np.tan(np.radians(74) / 2)  # OW2 ~74 deg vertical FOV
    d_expected = fy * wall_height_m / h_px
    scale = d_expected * da_med
    return float(scale)


def calibrate_scale(da_depth, corners_px, corners_world, yaw, pitch, t, K):
    R = R_no_roll(yaw, pitch)
    cam_pts = corners_world @ R.T + t
    ze = cam_pts[:, 2]
    if (ze <= 0).any():
        return None, None
    H, W = da_depth.shape
    vals = []
    for (u, v) in corners_px:
        ui, vi = int(round(u)), int(round(v))
        vals.append(da_depth[vi, ui] if (0 <= ui < W and 0 <= vi < H) else np.nan)
    vals = np.array(vals); ok = np.isfinite(vals) & (vals > 1e-6)
    if ok.sum() < 2:
        return None, None
    da, ze = vals[ok], ze[ok]
    s = float((da * ze).sum() / (da * da).sum())
    return s, float(np.sqrt(np.mean((s * da - ze) ** 2)))


# ---------------------------------------------------------------------
# Map structures: voxel-hashed cloud + 2D floor coverage grid
# ---------------------------------------------------------------------

class VoxelCloud:
    """Sparse occupied-voxel set with running mean colour/normal accum."""
    def __init__(self, voxel: float = 0.15):
        self.voxel = voxel
        self.cells: dict[tuple, list] = {}      # ijk -> [sumX,sumY,sumZ,n]

    def add(self, pts: np.ndarray):
        if len(pts) == 0:
            return 0
        keys = np.floor(pts / self.voxel).astype(np.int64)
        added = 0
        for p, k in zip(pts, keys):
            kk = (int(k[0]), int(k[1]), int(k[2]))
            c = self.cells.get(kk)
            if c is None:
                self.cells[kk] = [p[0], p[1], p[2], 1]; added += 1
            else:
                c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; c[3] += 1
        return added

    def points(self) -> np.ndarray:
        if not self.cells:
            return np.zeros((0, 3), np.float32)
        return np.array([[c[0] / c[3], c[1] / c[3], c[2] / c[3]]
                         for c in self.cells.values()], np.float32)

    def clear(self):
        self.cells.clear()

    def __len__(self):
        return len(self.cells)


class CoverageGrid:
    """2D floor-plan occupancy of where the camera has LOOKED (footprints
    of unprojected points) + visited camera cells + per-cell view-yaw
    bins, so the explorer can find frontiers and unobserved directions."""
    def __init__(self, cell: float = 0.5, yaw_bins: int = 8):
        self.cell = cell
        self.yaw_bins = yaw_bins
        self.seen: set[tuple] = set()          # floor cells with geometry
        self.visited: set[tuple] = set()       # cells the camera stood in
        self.view: dict[tuple, set] = {}       # cell -> set of yaw bins looked

    def _c(self, x, z):
        return (int(math.floor(x / self.cell)), int(math.floor(z / self.cell)))

    def observe(self, world_pts, cam_xz, yaw):
        for p in world_pts[::4]:
            self.seen.add(self._c(p[0], p[2]))
        vc = self._c(cam_xz[0], cam_xz[1])
        self.visited.add(vc)
        b = int(((yaw % (2 * math.pi)) / (2 * math.pi)) * self.yaw_bins) % self.yaw_bins
        self.view.setdefault(vc, set()).add(b)

    def frontier_cells(self):
        """Seen floor cells that have an unseen 4-neighbour = exploration
        frontier."""
        fr = []
        for (i, j) in self.seen:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (i + di, j + dj) not in self.seen:
                    fr.append((i, j)); break
        return fr

    def unobserved_yaws(self, cam_xz):
        vc = self._c(cam_xz[0], cam_xz[1])
        done = self.view.get(vc, set())
        return [b for b in range(self.yaw_bins) if b not in done]

    def stats(self):
        return {"seen_cells": len(self.seen), "visited_cells": len(self.visited),
                "frontier_cells": len(self.frontier_cells())}

    def reset(self):
        self.seen.clear()
        self.visited.clear()
        self.view.clear()


# ---------------------------------------------------------------------
# Camera orientation in the Y-up world used by the passive mapper.
#   camera frame: x right, y up, z forward (optical axis)
#   world frame : x east,  y up, z north
#   C(yaw, pitch) = Ry(yaw) @ Rx(pitch)  maps camera → world.
#   yaw   : 0 = north, increases turning right (east at +90°)
#   pitch : up positive, 0 = level
# Image coordinates are y-DOWN; F flips between the two.
# ---------------------------------------------------------------------

_F_IMG = np.diag([1.0, -1.0, 1.0])


def cam_rotation_up(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    return Ry @ Rx


def rel_rotation_img(yaw0, pitch0, yaw1, pitch1) -> np.ndarray:
    """Rotation taking directions in camera-0 IMAGE coords (y down) to
    camera-1 image coords: R = F · C1ᵀ · C0 · F."""
    R_rel = cam_rotation_up(yaw1, pitch1).T @ cam_rotation_up(yaw0, pitch0)
    return _F_IMG @ R_rel @ _F_IMG


def rotation_flow(K: np.ndarray, R_img: np.ndarray, W: int, H: int):
    """Pixel displacement field (du, dv) of a pure camera rotation:
    p' = K · R_img · K⁻¹ · p.  Subtract it from measured optical flow to
    leave the translational part only."""
    M = K @ R_img @ np.linalg.inv(K)
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]
    xp = M[0, 0] * u + M[0, 1] * v + M[0, 2]
    yp = M[1, 0] * u + M[1, 1] * v + M[1, 2]
    wp = M[2, 0] * u + M[2, 1] * v + M[2, 2]
    wp = np.where(np.abs(wp) < 1e-6, 1e-6, wp)
    return (xp / wp - u).astype(np.float32), (yp / wp - v).astype(np.float32)


def radial_depth(accum_x: np.ndarray, accum_y: np.ndarray, baseline_m: float,
                 foe_px, min_disp: float = 0.5) -> np.ndarray:
    """Depth from accumulated TRANSLATIONAL flow under forward motion.
    A point at depth Z moves radially away from the focus of expansion by
    r_px · T / Z, so  Z = r_px · T / radial.  foe_px = (x, y) of the FOE:
    the image centre for motion along the optical axis, shifted down by
    f·tan(pitch) when walking horizontally with a pitched camera (pass
    baseline_m = D·cos(pitch) in that case)."""
    H, W = accum_x.shape
    xg = (np.arange(W, dtype=np.float32) - float(foe_px[0]))[None, :]
    yg = (np.arange(H, dtype=np.float32) - float(foe_px[1]))[:, None]
    rg = np.sqrt(xg ** 2 + yg ** 2) + 1e-3
    radial = accum_x * xg / rg + accum_y * yg / rg
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(radial >= min_disp, rg * baseline_m / radial,
                        np.nan).astype(np.float32)


# ---------------------------------------------------------------------
# Floor fit (v-disparity).
# A level camera at height h sees the floor at  z = h / tan_v  where
# tan_v = (v - cy) / fy  (positive below the horizon), i.e. inverse depth
# is LINEAR in the row coordinate.  With the camera pitched up by p the
# same holds for the effective tangent  tan_eff = tan_v·cos p − sin p
# (the angle below the TRUE horizon):   1/z = tan_eff / h.
# Written out in the raw row coordinate,
#       1/z = (cos p / h) · tan_v − sin p / h
# so a 2-parameter line in (tan_v, 1/z) measures BOTH the camera height
# and the pitch, provided the floor spans enough rows.
# Fitting that line robustly:
#   * metric depth (flow):  segments floor pixels, gives effective camera
#     height c (c / h = depth-scale error) and the pitch estimate.
#   * DA relative output (inverse depth up to an affine map, raw = a/z + b):
#     raw = (a/h)·tan_eff + b  →  a and b from a line fit, making the
#     whole frame metric.
# ---------------------------------------------------------------------

CAMERA_H_DEFAULT = 1.6   # Mei eye height above the floor (metres)


def camera_height(map_dir, default: float = None) -> float:
    """Camera height for a map: the value stream_map.py calibrated from the
    game's walking speed (floor_speed.json "cam_h") when there is one, else
    the default."""
    import json, os
    default = CAMERA_H_DEFAULT if default is None else default
    try:
        p = os.path.join(str(map_dir), "floor_speed.json")
        if os.path.exists(p):
            v = json.loads(open(p).read()).get("cam_h")
            if v:
                return float(v)
    except Exception:
        pass
    return float(default)

# Screen regions that never show the floor, as fractions of (W, H):
# ((x0, y0), (x1, y1)).  Weapon viewmodel bottom-right, ability HUD
# bottom-left (measured on 2560x1440 Mei frames).
FLOOR_EXCLUDE_BOXES = (((0.52, 0.45), (1.00, 1.00)),   # weapon viewmodel
                       ((0.00, 0.82), (0.26, 1.00)),   # ability / health HUD
                       ((0.45, 0.78), (0.54, 0.95)))   # ammo ring under the crosshair


def floor_candidate_grid(H: int, W: int, step: int, K: np.ndarray,
                         pitch: float = 0.0, min_angle_deg: float = 8.0,
                         exclude=FLOOR_EXCLUDE_BOXES):
    """Sampled pixel grid that may see the floor.

    Returns (rows, cols, tan_eff, tan_u, cand, tan_v) — 2-D arrays on the
    step-subsampled grid (same grid as _unproject_depth_fwd with the same
    step).  tan_eff is the tangent of the angle below the TRUE horizon for
    the given camera pitch; cand marks pixels >= min_angle_deg below it and
    outside the excluded screen boxes."""
    rows = np.arange(0, H, step)
    cols = np.arange(0, W, step)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    tan_v = (rr - K[1, 2]) / K[1, 1]
    tan_u = (cc - K[0, 2]) / K[0, 0]
    tan_eff = tan_v * math.cos(pitch) - math.sin(pitch)
    cand = tan_eff > math.tan(math.radians(min_angle_deg))
    for (x0, y0), (x1, y1) in exclude:
        cand &= ~((cc >= x0 * W) & (cc < x1 * W) &
                  (rr >= y0 * H) & (rr < y1 * H))
    return rr, cc, tan_eff, tan_u, cand, tan_v


def ransac_line(x: np.ndarray, y: np.ndarray, tol, n_iter: int = 300,
                min_dx: float = 0.03, seed: int = 0, rel: bool = False):
    """Robust y = m*x + b over 1-D samples.  Returns (m, b, inlier_mask)
    or None.  Two-point hypotheses, then two least-squares refits on the
    inliers.  With rel=True the tolerance is relative: |res| < tol·|pred|."""
    n = len(x)
    if n < 8:
        return None
    rng = np.random.default_rng(seed)

    def _inl(m, b):
        pred = m * x + b
        res = np.abs(y - pred)
        return res < (tol * np.abs(pred) if rel else tol)

    best_k, best = 0, None
    ii = rng.integers(0, n, size=n_iter)
    jj = rng.integers(0, n, size=n_iter)
    for i, j in zip(ii, jj):
        dx = x[i] - x[j]
        if abs(dx) < min_dx:
            continue
        m = (y[i] - y[j]) / dx
        b = y[i] - m * x[i]
        k = int(_inl(m, b).sum())
        if k > best_k:
            best_k, best = k, (m, b)
    if best is None:
        return None
    m, b = best
    for _ in range(2):
        inl = _inl(m, b)
        if inl.sum() < 3:
            return None
        A = np.vstack([x[inl], np.ones(int(inl.sum()))]).T
        (m, b), *_ = np.linalg.lstsq(A, y[inl], rcond=None)
    return float(m), float(b), _inl(m, b)


def fit_floor_disparity(da_raw: np.ndarray, K: np.ndarray,
                        cam_h: float = CAMERA_H_DEFAULT, step: int = 8,
                        pitch: float = 0.0,
                        tol_frac: float = 0.04, min_frac: float = 0.30,
                        min_pts: int = 300):
    """Per-frame affine calibration of relative (inverse) DA output from
    the floor, for a camera at the given pitch.  Returns None when no
    convincing floor line is found, else
      {a, b, m, frac, n, rows, cols, inlier}
    with metric depth = a / (raw - b)  (use da_to_metric(raw, a, b)).
    rows/cols/inlier are on the step grid (inlier is a 2-D bool array)."""
    H, W = da_raw.shape
    rr, cc, tan_eff, _, cand, _ = floor_candidate_grid(H, W, step, K, pitch)
    raw = da_raw[rr, cc]
    cand &= np.isfinite(raw)
    if cand.sum() < min_pts:
        return None
    x = tan_eff[cand].astype(np.float64)
    y = raw[cand].astype(np.float64)
    lo, hi = np.percentile(y, [3, 97])
    tol = tol_frac * max(hi - lo, 1e-6)
    res = ransac_line(x, y, tol)
    if res is None:
        return None
    m, b, inl = res
    frac = float(inl.mean())
    n = int(inl.sum())
    # Disparity must grow toward the bottom of the frame (m > 0) and the
    # implied depth scale must be positive.
    if m <= 0 or frac < min_frac or n < min_pts:
        return None
    inlier = np.zeros_like(cand)
    inlier[cand] = inl
    return {"a": float(m * cam_h), "b": float(b), "m": float(m),
            "frac": frac, "n": n, "rows": rr, "cols": cc, "inlier": inlier}


def fit_floor_line_metric(tan_v: np.ndarray, d: np.ndarray,
                          cam_h: float = CAMERA_H_DEFAULT, pitch: float = 0.0,
                          tol_frac: float = 0.08, min_frac: float = 0.25,
                          min_pts: int = 200, min_span: float = 0.12):
    """Core metric floor test on 1-D samples (raw row tangent tan_v and
    z-depth d).  Fits  1/d = A·tan_v + B  robustly.
      A = cos(p)/h,  B = −sin(p)/h   →   p = atan2(−B, A),  h = cos(p)/A
    When the inlier rows span less than min_span in tan_v the intercept is
    poorly determined and pitch_est is None.  Returns None or
      {c, scale, c_line, pitch_est, frac, n, span, inlier}
    c       = effective camera height = median over inliers of d·tan_eff at
              the GIVEN pitch (robust; use this for scale = cam_h / c)
    c_line  = height implied by the 2-parameter line (diagnostic)."""
    ok = np.isfinite(d) & (d > 0) & np.isfinite(tan_v)
    if ok.sum() < min_pts:
        return None
    x = tan_v[ok].astype(np.float64)
    q = 1.0 / d[ok].astype(np.float64)
    res = ransac_line(x, q, tol_frac, rel=True)
    if res is None:
        return None
    A, B, inl = res
    n = int(inl.sum())
    frac = float(n / ok.sum())
    if A <= 0 or frac < min_frac or n < min_pts:
        return None
    span = float(x[inl].max() - x[inl].min())
    pitch_est = None
    if span >= min_span:
        p_fit = math.atan2(-B, A)
        if abs(p_fit - pitch) < math.radians(35.0):
            pitch_est = p_fit
    c_line = (math.cos(pitch_est) / A) if pitch_est is not None else None
    # Camera height from the inliers directly: each floor pixel's drop below
    # the camera is d·tan_eff with the GIVEN pitch, and the median of that is
    # robust to the slope/intercept trade-off that bends the line when far
    # floor depths are compressed.  This is the value to scale by.
    tan_eff = x[inl] * math.cos(pitch) - math.sin(pitch)
    c = float(np.median(d[ok][inl] * tan_eff))
    if not (0.3 * cam_h < c < 3.0 * cam_h):
        return None
    inlier = np.zeros(len(d), bool)
    inlier[np.flatnonzero(ok)[inl]] = True
    return {"c": c, "scale": float(cam_h / c), "c_line": c_line,
            "pitch_est": pitch_est, "frac": frac, "n": n, "span": span,
            "inlier": inlier}


def fit_floor_metric(depth: np.ndarray, K: np.ndarray,
                     cam_h: float = CAMERA_H_DEFAULT, step: int = 6,
                     pitch: float = 0.0, **kw):
    """Floor pixels, effective camera height and pitch estimate from a
    metric z-depth map.  Returns None or
      {c, scale, pitch_est, frac, n, span, rows, cols, inlier}
    on the step grid (inlier is a 2-D bool array aligned with rows/cols)."""
    H, W = depth.shape
    rr, cc, _, _, cand, tan_v = floor_candidate_grid(H, W, step, K, pitch)
    z = depth[rr, cc]
    cand &= np.isfinite(z) & (z > 0)
    if cand.sum() < kw.get("min_pts", 200):
        return None
    res = fit_floor_line_metric(tan_v[cand].astype(np.float64),
                                z[cand].astype(np.float64), cam_h, pitch, **kw)
    if res is None:
        return None
    inlier = np.zeros_like(cand)
    inlier[cand] = res.pop("inlier")
    res.update({"rows": rr, "cols": cc, "inlier": inlier})
    return res


# ---------------------------------------------------------------------
# Standing things (the solid-object layer).
# Monocular depth is only worth trusting on textured pixels (the flow
# had something to track) and only near the camera, and the floor is
# placed better by its image row than by its depth.  So a "solid"
# sample is a textured pixel ABOVE the floor band (where floor cannot
# appear), within d_max, whose height above the floor is plausible for
# a wall or prop.  render_ground.solid_cells accumulates them over
# bursts; cells several bursts agree on become boxes.
# ---------------------------------------------------------------------

SOLID_EXCLUDE_BOXES = FLOOR_EXCLUDE_BOXES + (((0.00, 0.00), (1.00, 0.06)),)  # + top banner


def load_screen_masks(path, shape=None):
    """masks.npz written by make_masks.py → {"hud", "gun", "any"} bool arrays,
    resized (nearest) to shape = (H, W) when given.  None if there is no
    file, so callers can fall back to the exclusion boxes."""
    import os
    if path is None or not os.path.exists(str(path)):
        return None
    z = np.load(str(path), allow_pickle=False)
    H, W = (int(v) for v in z["shape"])
    out = {}
    for key in ("hud", "gun"):
        m = np.unpackbits(z[key])[:H * W].reshape(H, W).astype(bool)
        if shape is not None and tuple(shape) != (H, W):
            import cv2
            m = cv2.resize(m.astype(np.uint8), (int(shape[1]), int(shape[0])),
                           interpolation=cv2.INTER_NEAREST) > 0
        out[key] = m
    out["any"] = out["hud"] | out["gun"]
    return out


def texture_strength(gray_small: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of a small grayscale frame."""
    import cv2
    g = gray_small.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def standing_samples(depth: np.ndarray, gray_small: np.ndarray, K: np.ndarray,
                     pitch: float = 0.0, cam_h: float = CAMERA_H_DEFAULT,
                     step: int = 8, d_max: float = 8.0, tex_thresh: float = 12.0,
                     h_min: float = 0.3, h_max: float = 4.5,
                     floor_angle_deg: float = 8.0, exclude=SOLID_EXCLUDE_BOXES):
    """Textured samples of things standing above the floor.

    depth is a full-res metric z-depth map, gray_small a grayscale
    thumbnail of the same frame (any size; the flow thumbnail is fine).
    Samples lie on the step grid, above the floor band (less than
    floor_angle_deg below the true horizon), closer than d_max, outside
    the HUD boxes, and h_min..h_max metres above the floor under the
    camera.  Returns (u, v, d) float arrays."""
    H, W = depth.shape
    rows = np.arange(0, H, step)
    cols = np.arange(0, W, step)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    z = depth[rr, cc].astype(np.float64)
    fy, cy = K[1, 1], K[1, 2]
    tan_v = (rr - cy) / fy
    cp, sp = math.cos(pitch), math.sin(pitch)
    tan_eff = tan_v * cp - sp
    ok = tan_eff < math.tan(math.radians(floor_angle_deg))
    ok &= np.isfinite(z) & (z > 0.5) & (z < d_max)
    tex = texture_strength(gray_small)
    th, tw = tex.shape
    ti = np.clip((rr * th) // H, 0, th - 1)
    tj = np.clip((cc * tw) // W, 0, tw - 1)
    ok &= tex[ti, tj] > tex_thresh
    for (x0, y0), (x1, y1) in exclude:
        ok &= ~((cc >= x0 * W) & (cc < x1 * W) & (rr >= y0 * H) & (rr < y1 * H))
    # height above the floor under the camera, in the pitched camera frame
    y_c = -tan_v * z * cp + z * sp
    h = cam_h + y_c
    ok &= (h > h_min) & (h < h_max)
    return cc[ok].astype(np.float64), rr[ok].astype(np.float64), z[ok]


def unproject_uvd(u, v, d, K: np.ndarray, yaw: float, pitch: float = 0.0,
                  cam_pos=(0.0, CAMERA_H_DEFAULT, 0.0)) -> np.ndarray:
    """Pixels (u, v) with z-depth d → world points (Y up) for a camera at
    cam_pos, yawed (right turn positive, forward = (sin yaw, 0, cos yaw))
    and pitched (up positive).  Same convention as the cartographer's
    _unproject_depth_fwd."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = np.asarray(u, float); v = np.asarray(v, float); d = np.asarray(d, float)
    x = (u - cx) / fx * d
    y = -(v - cy) / fy * d
    cp, sp = math.cos(pitch), math.sin(pitch)
    yc = y * cp + d * sp
    zc = -y * sp + d * cp
    cyw, syw = math.cos(yaw), math.sin(yaw)
    R = np.array([[cyw, 0.0, syw], [0.0, 1.0, 0.0], [-syw, 0.0, cyw]])
    return np.stack([x, yc, zc], axis=-1) @ R.T + np.asarray(cam_pos, float)


SPLAT_DEPTH = False      # plane_model --splat-depth: the per-keyframe stage reads <map>/splat_depth/burst_NNNN.npz (splat_depth.py) instead of DepthAnything


def apply_da_recon(md, b, da_raw):
    """recon_depth.py's monotone remap of this keyframe's raw DepthAnything output, when it exists
    (frames/burst_NNNN/da_recon.npz: knots q and their reconciled values v); otherwise the raw as it is.
    With SPLAT_DEPTH on, the splat-derived depth instead, as metric inverse depth (1/z, a = 1, b = 0) on the pixels
    this keyframe owns (no other camera sees them from closer), NaN elsewhere, at da_raw's resolution."""
    import numpy as _np
    from pathlib import Path as _P
    if SPLAT_DEPTH:
        import cv2 as _cv
        sp = _P(md) / "splat_depth" / f"burst_{int(b):04d}.npz"
        if not sp.exists():
            return _np.full(da_raw.shape, _np.nan, _np.float32)
        z = _np.load(sp); d = z["depth"].astype(_np.float32)
        own = _cv.morphologyEx(z["owned"].astype(_np.uint8), _cv.MORPH_CLOSE, _np.ones((3, 3), _np.uint8)) > 0     # owners first: each surface is segmented and fitted by the view that owns it
        d[~own] = _np.nan
        inv = _np.where(_np.isfinite(d) & (d > 0.05), 1.0 / _np.maximum(d, 0.05), _np.nan).astype(_np.float32)
        return _cv.resize(inv, (da_raw.shape[1], da_raw.shape[0]), interpolation=_cv.INTER_NEAREST)
    p = _P(md) / "frames" / f"burst_{int(b):04d}" / "da_recon.npz"
    if not p.exists():
        return da_raw
    z = _np.load(p)
    return _np.interp(da_raw, z["q"].astype(_np.float64), z["v"].astype(_np.float64)).astype(da_raw.dtype)


def splat_owned(md, b, shape):
    """splat_depth.py's owner mask for this keyframe (the pixels no other camera sees from closer), resized to
    shape (H, W) by nearest neighbour; None when there is no splat depth."""
    import numpy as _np
    from pathlib import Path as _P
    import cv2 as _cv
    sp = _P(md) / "splat_depth" / f"burst_{int(b):04d}.npz"
    if not sp.exists():
        return None
    own = _np.load(sp)["owned"].astype(_np.uint8)
    return _cv.resize(own, (shape[1], shape[0]), interpolation=_cv.INTER_NEAREST) > 0
