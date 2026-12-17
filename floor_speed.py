#!/usr/bin/env python3
"""Measure the walking speed from the floor itself.

  py -3.12 floor_speed.py --map kingsrow3 --maps-dir D:\\maps

Consecutive frames inside a burst are ~1/12 s apart, so the floor moves
less than one tile between them: registering the floor texture of frame i
against frame i+1 is unambiguous.  Each frame's lower half is projected
onto the floor plane (eye --cam-h above it, per-frame yaw and pitch from
depth.npz) into a north-up orthophoto, high-pass filtered; the shift that
best aligns two consecutive orthophotos (normalised cross-correlation) is
the camera displacement, and displacement / time is the speed, in the
same metres the depth uses.  A single pair can lock onto the wrong repeat of
a periodic floor, so instead every W-only, no-turn pair contributes its
correlation as a function of the walking SPEED (shift / its own frame
interval); the false repeats land at different speeds for different
intervals while the true speed is common, and the combined profile peaks
there.  fix_poses.py reads the result (floor_speed.json) automatically.

Needs frames saved by the current cartographer (frame_t_ns / frame_yaw /
frame_pitch in depth.npz) and masks.npz from make_masks.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import carto_geom as G

CELL = 0.03


def ortho(gray, valid, K, yaw, pitch, cam_h, near=1.0, far=6.0, half=7.0):
    """North-up orthophoto of the floor around the camera, by sampling the
    image at every floor cell through the ground-plane homography (no
    splatting, so no camera-fixed hole pattern for the correlation to lock
    onto).  Returns (high-passed image, mask, camera cell)."""
    H, W = gray.shape
    n = int(round(2 * half / CELL)); c = n // 2
    ii, jj = np.mgrid[0:n, 0:n]
    X = np.stack([(jj - c + 0.5) * CELL, np.full(ii.shape, -cam_h), (ii - c + 0.5) * CELL], -1).reshape(-1, 3)
    # world (relative to the camera, y up) -> OpenCV camera frame: invert cam_to_world's rotation
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = X[:, 0] * cy_ - X[:, 2] * sy_                    # undo yaw
    zc = X[:, 0] * sy_ + X[:, 2] * cy_
    y = X[:, 1]
    yl = y * cp - zc * sp                                # undo pitch
    zl = y * sp + zc * cp
    Xc = np.stack([x, -yl, zl], -1)                      # y down
    front = Xc[:, 2] > 0.3
    uvw = Xc @ K.T
    u = np.where(front, uvw[:, 0] / np.maximum(uvw[:, 2], 1e-6), -1)
    v = np.where(front, uvw[:, 1] / np.maximum(uvw[:, 2], 1e-6), -1)
    dist = np.hypot(X[:, 0], X[:, 2])
    inside = front & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (dist > near) & (dist < far)
    mapx = np.where(inside, u, -1).astype(np.float32).reshape(n, n)
    mapy = np.where(inside, v, -1).astype(np.float32).reshape(n, n)
    img = cv2.remap(gray.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    vm = cv2.remap(valid.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    mask = inside.reshape(n, n) & vm
    mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # high-pass with normalised convolution so the mask border leaves no ring
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(img * m, (0, 0), 6); den = cv2.GaussianBlur(m, (0, 0), 6)
    local_mean = num / np.maximum(den, 1e-3)
    hp = np.where(mask, img - local_mean, 0).astype(np.float32)
    # unit variance inside the mask so the score is comparable between frames
    sd = float(hp[mask].std()) + 1e-6
    return (hp / sd).astype(np.float32), mask, c


def register(ia, ma, ib, mb, c, yaw, max_fwd=1.3, max_lat=0.35, min_overlap=0.6):
    """Displacement (dx east, dz north) of camera b relative to camera a.
    Candidate shifts run along the view heading (−0.2..max_fwd m forward,
    ±max_lat sideways); each is scored by zero-mean normalised correlation
    over the cells BOTH frames cover at that shift, so a shift is never
    favoured just because the footprints coincide."""
    n = ia.shape[0]
    fwd = np.array([math.sin(yaw), math.cos(yaw)]); lat = np.array([math.cos(yaw), -math.sin(yaw)])
    best = (-2.0, 0.0, 0.0); scores = []
    n_tpl = int(mb.sum())
    if n_tpl < 300:
        return None
    for s_f in np.arange(-0.2, max_fwd + 1e-9, CELL):
        for s_l in np.arange(-max_lat, max_lat + 1e-9, CELL):
            d = s_f * fwd + s_l * lat                       # camera b sits at +d relative to a
            kx = int(round(d[0] / CELL)); kz = int(round(d[1] / CELL))
            # frame b's cell (r, q) is world (q - c + kx, r - c + kz) in a's grid
            r0, r1 = max(0, -kz), min(n, n - kz); q0, q1 = max(0, -kx), min(n, n - kx)
            if r1 <= r0 or q1 <= q0:
                continue
            A = ia[r0 + kz:r1 + kz, q0 + kx:q1 + kx]; B = ib[r0:r1, q0:q1]
            M = ma[r0 + kz:r1 + kz, q0 + kx:q1 + kx] & mb[r0:r1, q0:q1]
            k = int(M.sum())
            if k < min_overlap * n_tpl:
                continue
            a = A[M]; b = B[M]
            a = a - a.mean(); b = b - b.mean()
            den = math.sqrt(float(a @ a) * float(b @ b)) + 1e-9
            sc = float(a @ b) / den
            scores.append((sc, s_f, s_l))
            if sc > best[0]:
                best = (sc, s_f, s_l)
    if not scores:
        return None
    sc, s_f, s_l = best
    far = [v for v, f_, l_ in scores if abs(f_ - s_f) > 0.15 or abs(l_ - s_l) > 0.15]
    second = max(far) if far else -1.0
    d = s_f * fwd + s_l * lat
    return float(d[0]), float(d[1]), sc, sc - second


def profile(ia, ma, ib, mb, c, yaw, speeds, dt, lat_cells=1, min_overlap=0.5):
    """Correlation of the pair at the forward shift each candidate speed
    implies (max over a ±lat_cells sideways wobble).  NaN where the frames
    no longer overlap enough."""
    n = ia.shape[0]
    fwd = np.array([math.sin(yaw), math.cos(yaw)]); lat = np.array([math.cos(yaw), -math.sin(yaw)])
    n_tpl = int(mb.sum()); out = np.full(len(speeds), np.nan)
    if n_tpl < 300:
        return out
    for i, v in enumerate(speeds):
        best = np.nan
        for l in range(-lat_cells, lat_cells + 1):
            d = v * dt * fwd + l * CELL * lat
            kx = int(round(d[0] / CELL)); kz = int(round(d[1] / CELL))
            r0, r1 = max(0, -kz), min(n, n - kz); q0, q1 = max(0, -kx), min(n, n - kx)
            if r1 <= r0 or q1 <= q0:
                continue
            M = ma[r0 + kz:r1 + kz, q0 + kx:q1 + kx] & mb[r0:r1, q0:q1]
            if int(M.sum()) < min_overlap * n_tpl:
                continue
            a = ia[r0 + kz:r1 + kz, q0 + kx:q1 + kx][M]; b = ib[r0:r1, q0:q1][M]
            a = a - a.mean(); b = b - b.mean()
            sc = float(a @ b) / (math.sqrt(float(a @ a) * float(b @ b)) + 1e-9)
            best = sc if np.isnan(best) else max(best, sc)
        out[i] = best
    return out


def flow_step(g0, g1, valid, K, pitch, cam_h, near=1.0, far=8.0, tex_thresh=10.0, s_max=1.5):
    """Forward step (m) between two frames from the floor's image flow.
    Each floor pixel's depth follows from its row (eye cam_h above a level
    floor); for a forward step s along the level heading its image position
    is predicted exactly, so s is solved per pixel against the measured
    flow and taken as a robust median.  Returns (s, n_pixels, spread)."""
    H, W = g0.shape
    f = K[0, 0]; cx, cy = K[0, 2], K[1, 2]
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, pyr_scale=0.5, levels=5, winsize=21,
                                        iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
    gx = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3)
    tex = np.sqrt(gx * gx + gy * gy)
    vv, uu = np.mgrid[0:H, 0:W]
    cp, sp = math.cos(pitch), math.sin(pitch)
    tan_eff = ((vv - cy) / f) * cp - sp
    with np.errstate(divide="ignore"):
        z = np.where(tan_eff > 1e-3, cam_h / tan_eff, np.nan)        # floor depth by row
    sel = valid & np.isfinite(z) & (z > near) & (z < far) & (tex > tex_thresh)
    sel[::1, ::1] &= (vv % 3 == 0) & (uu % 3 == 0)                   # subsample
    if sel.sum() < 200:
        return None
    u0 = uu[sel].astype(np.float64); v0 = vv[sel].astype(np.float64); zz = z[sel]
    X = np.stack([(u0 - cx) / f * zz, (v0 - cy) / f * zz, zz], -1)     # OpenCV camera coords
    hdir = np.array([0.0, sp, cp])                                     # level forward, in the pitched camera frame
    fx_m = flow[..., 0][sel]; fy_m = flow[..., 1][sel]
    ss = np.arange(0.0, s_max + 1e-9, 0.01)
    best_err = np.full(len(zz), np.inf); best_s = np.zeros(len(zz))
    for s_ in ss:
        P = X - s_ * hdir
        u1 = f * P[:, 0] / P[:, 2] + cx; v1 = f * P[:, 1] / P[:, 2] + cy
        err = (u1 - u0 - fx_m) ** 2 + (v1 - v0 - fy_m) ** 2
        better = err < best_err
        best_err[better] = err[better]; best_s[better] = s_
    ok = best_err < 9.0                                                # within 3 px of the measured flow
    if ok.sum() < 100:
        return None
    s_med = float(np.median(best_s[ok]))
    spread = float(np.percentile(best_s[ok], 75) - np.percentile(best_s[ok], 25))
    return s_med, int(ok.sum()), spread


def rot_cam_to_world(yaw, pitch):
    """3x3 rotation taking OpenCV camera coords to world (x east, y up, z north)."""
    from plane_model import cam_to_world
    return np.stack([cam_to_world(np.eye(3)[k], yaw, pitch) for k in range(3)], axis=1)


def homography_step(g0, g1, valid, K, yaw0, pitch0, yaw1, pitch1, cam_h, s_max=1.6, ds=0.01):
    """Forward step between two frames from the floor (tile-consensus
    odometer in floor_odometry.py).  Returns (step_m, score, margin, profile
    over np.arange(0, s_max, ds)) or None.  margin = score minus the score
    of standing still (0 when the answer is standing still)."""
    from floor_odometry import Odometer
    H, W = g0.shape
    ok = ~Odometer.widen_mask(~valid, int(round(16 * W / 1280)))
    odo = Odometer(K, cam_h, ok, tile=max(16, int(round(24 * W / 640))))
    r = odo.step(g0, g1, yaw0, pitch0, yaw1, pitch1, (0.0, s_max), (0.0, 0.0), coarse=0.04, fine=ds)
    if r is None:
        return None
    prof = np.interp(np.arange(0.0, s_max + 1e-9, ds), r["grid"], r["profile"])
    margin = (r["score"] - r["zero"]) if (r["fwd"] > 0.1 and np.isfinite(r["zero"])) else 0.0
    return r["fwd"], r["score"], margin, prof

def _vp_misfit(d, a, b, m):
    """Angle (deg) between each segment and the direction from its midpoint
    to the vanishing point of d (potemkin_demo geometry.py)."""
    tov = d[None, :2] * m[:, 2:3] - m[:, :2] * d[2]
    sd = b[:, :2] - a[:, :2]
    c = np.abs((tov * sd).sum(1)) / (np.linalg.norm(tov, axis=1) * np.linalg.norm(sd, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, 0, 1)))


def fit_direction(S, K, thr_deg=1.0, iters=30, max_segs=300):
    """3-D direction whose vanishing point best explains segments S (N,4),
    RANSAC-seeded then refined on inliers (ported from potemkin_demo).  Only the
    max_segs longest segments take part: a facade-rich frame has thousands, and
    1500 RANSAC rounds over all of them took 11 s on the live mapper."""
    if len(S) > max_segs:
        L_ = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
        S = S[np.argsort(L_)[::-1][:max_segs]]
    Ki = np.linalg.inv(K)
    a = (Ki @ np.c_[S[:, :2], np.ones(len(S))].T).T
    b = (Ki @ np.c_[S[:, 2:], np.ones(len(S))].T).T
    m = (a + b) / 2
    l = np.cross(a, b); l /= np.linalg.norm(l, axis=1, keepdims=True)
    w = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    inl = np.ones(len(S), bool)
    if len(S) > 8:
        rng = np.random.default_rng(0); best = -1.0
        for _ in range(min(1500, 4 * len(S))):
            i, j = rng.choice(len(S), 2, replace=False)
            d0 = np.cross(l[i], l[j]); n0 = np.linalg.norm(d0)
            if n0 < 1e-9:
                continue
            ok = _vp_misfit(d0 / n0, a, b, m) < 1.0
            sc = w[ok].sum()
            if sc > best:
                best, inl = sc, ok
    d = None
    for _ in range(iters):
        A = (l[inl] * w[inl, None]).T @ l[inl]
        d = np.linalg.eigh(A)[1][:, 0]
        new = _vp_misfit(d, a, b, m) < thr_deg
        if new.sum() < 8 or (new == inl).all():
            break
        inl = new
    return d, inl


def pitch_from_verticals(gray, valid, K, min_len=40, max_tilt=20, work_w=640):
    """Camera pitch (rad, up positive) from the vanishing point of the
    near-vertical edges: gravity in the y-down camera frame is
    (0, cos p, −sin p).  Returns (pitch, n_inliers) or None.
    Runs at work_w pixels wide with the standard LSD refinement: the advanced
    refinement on a full 1280 px frame of fine texture took 22 s on one spawn
    frame, which stalled the live odometer."""
    H0, W0 = gray.shape
    if W0 > work_w:
        f = work_w / W0; H1 = int(round(H0 * f))
        gray = cv2.resize(gray, (work_w, H1), interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid.astype(np.uint8), (work_w, H1), interpolation=cv2.INTER_NEAREST) > 0
        K = K.copy(); K[:2] *= f; min_len = min_len * f
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(gray)[0]
    if segs is None:
        return None
    segs = segs.reshape(-1, 4)
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    L = np.hypot(dx, dy); ang = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90
    mx = ((segs[:, 0] + segs[:, 2]) / 2).astype(int); my = ((segs[:, 1] + segs[:, 3]) / 2).astype(int)
    H, W = gray.shape
    keep = (L >= min_len) & (np.abs(np.abs(ang) - 90) < max_tilt) & valid[np.clip(my, 0, H - 1), np.clip(mx, 0, W - 1)]
    Sv = segs[keep]
    if len(Sv) < 12:
        return None
    d, inl = fit_direction(Sv, K)
    if d[1] < 0:
        d = -d
    return math.atan2(-d[2], d[1]), int(inl.sum())


def key_states(log_path):
    keys = []
    with open(log_path) as f:
        for line in f:
            if '"type":"key"' in line:
                e = json.loads(line)
                if e.get("name") in ("W", "A", "S", "D") and not e.get("repeat"):
                    keys.append((int(e["t_wall_ns"]), e["name"], e["event"] == "down"))
    keys.sort()
    return keys


def held(keys, t0, t1):
    """Keys down for the whole of [t0, t1] and keys touched at all in it."""
    st = {"W": False, "A": False, "S": False, "D": False}
    i = 0
    while i < len(keys) and keys[i][0] <= t0:
        st[keys[i][1]] = keys[i][2]; i += 1
    whole = {k: v for k, v in st.items()}
    touched = set(k for k, v in st.items() if v)
    while i < len(keys) and keys[i][0] <= t1:
        touched.add(keys[i][1]); whole[keys[i][1]] = whole[keys[i][1]] and keys[i][2]; st[keys[i][1]] = keys[i][2]; i += 1
    return whole, touched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow3"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--log", default=None, help="input.jsonl (default D:\\caps\\input.jsonl or /mnt/d/caps/input.jsonl)")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: the map's calibrated value, else %.2f m)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--max-speed", type=float, default=9.0)
    ap.add_argument("--method", choices=["homog", "flow", "ortho"], default="homog",
                    help="homog: warp frame i+1 onto frame i through the floor homography of each step (default); flow / ortho: earlier attempts")
    ap.add_argument("--pitch-offset", type=float, default=None, metavar="DEG",
                    help="correction to the recorded pitch (default: measured from vertical building edges)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    md = Path(args.maps_dir) / args.map
    if args.cam_h is None:
        args.cam_h = G.camera_height(md)
    import os
    log_path = args.log or ("/mnt/d/caps/input.jsonl" if os.name != "nt" else r"D:\caps\input.jsonl")
    keys = key_states(log_path)
    masks = G.load_screen_masks(md / "masks.npz")
    speeds = np.arange(0.0, args.max_speed + 1e-9, 0.1)
    profiles, labels = [], []
    flow_speeds = []
    pairs = []
    for d in sorted((md / "frames").glob("burst_*")):
        npz = d / "depth.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        if "frame_t_ns" not in z.files:
            print(f"{d.name}: no per-frame poses in depth.npz (older cartographer)"); continue
        t_ns = z["frame_t_ns"].astype(np.int64); yaws = z["frame_yaw"]; pitches = z["frame_pitch"]
        jpgs = sorted(glob.glob(str(d / "f*.jpg")))
        n = min(len(jpgs), len(t_ns))
        if n < 2:
            continue
        grays = []
        for f in jpgs[:n]:
            im = cv2.imread(f)
            grays.append(cv2.cvtColor(cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        H, W = grays[0].shape
        K = G.intrinsics(G.focal_from_fov(args.fov, W), W, H)
        valid = np.ones((H, W), bool)
        if masks is not None:
            valid &= ~cv2.resize(masks["any"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        valid[int(0.68 * H):int(0.76 * H), int(0.44 * W):int(0.56 * W)] = False     # "CHANGE HERO" prompt (spawn)
        orth = None
        for i in range(n - 1):
            dt = (t_ns[i + 1] - t_ns[i]) * 1e-9
            whole, touched = held(keys, int(t_ns[i]), int(t_ns[i + 1]))
            turn = abs(math.degrees(float(yaws[i + 1] - yaws[i])))
            if not (whole["W"] and touched == {"W"}) or dt <= 0.03 or turn > 1.5:
                continue                                   # W alone, held throughout, no turn: pure forward motion
            if args.method == "homog":
                pairs.append((grays[i], grays[i + 1], float(yaws[i]), float(pitches[i]), float(yaws[i + 1]), float(pitches[i + 1]), dt, d.name, i, valid, K))
                continue
            if args.method == "flow":
                r = flow_step(grays[i], grays[i + 1], valid, K, float(pitches[i]), args.cam_h)
                if r is None:
                    continue
                s_m, npx, spread = r
                flow_speeds.append((s_m / dt, npx, spread, d.name, i, dt))
                if args.verbose:
                    print(f"  {d.name} f{i:02d}->f{i + 1:02d}: dt {dt * 1000:.0f} ms, step {s_m:.2f} m -> {s_m / dt:.2f} m/s  ({npx} px, IQR {spread:.2f} m)")
                continue
            if orth is None:
                orth = [ortho(g, valid, K, float(yaws[j]), float(pitches[j]), args.cam_h) for j, g in enumerate(grays)]
            pr = profile(orth[i][0], orth[i][1], orth[i + 1][0], orth[i + 1][1], orth[i][2], float(yaws[i]), speeds, dt)
            if np.isfinite(pr).sum() < 10:
                continue
            profiles.append(pr); labels.append((d.name, i, dt))
            if args.verbose:
                k = int(np.nanargmax(pr))
                print(f"  {d.name} f{i:02d}->f{i + 1:02d}: dt {dt * 1000:.0f} ms, best speed alone {speeds[k]:.1f} m/s (score {pr[k]:.2f})")
    if args.method == "homog" and pairs:
        # The recorded pitch anchor (the loop's floor-line lock) can be off by
        # several degrees, and pitch trades off against the step along a ridge,
        # so the pitch must come from elsewhere: the lean of vertical edges.
        if args.pitch_offset is not None:
            pitch_off = math.radians(args.pitch_offset)
            print(f"pitch: offset {args.pitch_offset:+.1f}° given")
        else:
            diffs = []
            for (g0, g1, y0, p0, y1, p1, dt, name, i, vmask, Kk) in pairs:
                r = pitch_from_verticals(g0, vmask, Kk)
                if r is not None and r[1] >= 15:
                    diffs.append(r[0] - p0)
            if len(diffs) >= 3:
                pitch_off = float(np.median(diffs))
                print(f"pitch: vertical edges in {len(diffs)} frames put the true pitch {math.degrees(pitch_off):+.1f}° from the recorded one "
                      f"(IQR {math.degrees(np.percentile(diffs, 25)):+.1f}..{math.degrees(np.percentile(diffs, 75)):+.1f}°)")
            else:
                pitch_off = 0.0
                print("pitch: too few vertical edges; keeping the recorded pitch")
        flow_speeds = []; profiles = []
        for (g0, g1, y0, p0, y1, p1, dt, name, i, vmask, Kk) in pairs:
            r = homography_step(g0, g1, vmask, Kk, y0, p0 + pitch_off, y1, p1 + pitch_off, args.cam_h, s_max=1.6, ds=0.01)
            if r is None:
                continue
            s_m, score, margin, prof = r
            flow_speeds.append((s_m / dt, score, margin, name, i, dt))
            profiles.append(np.interp(speeds * dt, np.arange(0.0, 1.6 + 1e-9, 0.01), prof, left=np.nan, right=np.nan))
            if args.verbose:
                print(f"  {name} f{i:02d}->f{i + 1:02d}: dt {dt * 1000:.0f} ms, step {s_m:.2f} m -> {s_m / dt:.2f} m/s  (score {score:.2f}, margin {margin:.3f})")
        sp = np.array([x[0] for x in flow_speeds]); sc = np.array([x[1] for x in flow_speeds]); mg = np.array([x[2] for x in flow_speeds])
        moving = sp > 1.0
        good = moving & (sc >= 0.3) & (mg >= 0.05)
        P = np.array(profiles)[moving] if moving.any() else np.array(profiles)
        Z = (P - np.nanmean(P, axis=1, keepdims=True)) / (np.nanstd(P, axis=1, keepdims=True) + 1e-6)
        cnt = np.isfinite(Z).sum(axis=0); total = np.where(cnt >= max(3, 0.5 * len(P)), np.nanmean(Z, axis=0), -np.inf)
        v_comb = float(speeds[int(np.argmax(total))])
        v_med = float(np.median(sp[good])) if good.any() else float("nan")
        cal = md / "calibration.json"
        boot = json.loads(cal.read_text()).get("move_speed") if cal.exists() else None
        print(f"\nwalking speed from the floor: median of {int(good.sum())} confident moving pairs {v_med:.2f} m/s "
              f"(IQR {np.percentile(sp[good], 25) if good.any() else 0:.2f}..{np.percentile(sp[good], 75) if good.any() else 0:.2f}); combined profile {v_comb:.2f} m/s; "
              f"{int((~moving).sum())} of {len(sp)} W-only pairs were static (blocked)"
              + (f"; the Ice Wall bootstrap said {boot:.2f} m/s (ratio {v_med / boot:.2f})" if boot else ""))
        v = v_med if np.isfinite(v_med) else v_comb
        if np.isfinite(v) and v > 0:
            print(f"   (with the camera at {args.cam_h:.2f} m; a {5.5:.1f} m/s walk puts it at {args.cam_h * 5.5 / v:.2f} m — stream_map.py applies that)")
        # keep what stream_map.py calibrated (cam_h, and "speed" = the game's walk in that scale);
        # this measurement is recorded beside it, and sets "speed" only before a calibration exists
        fsj = md / "floor_speed.json"
        rec = json.loads(fsj.read_text()) if fsj.exists() else {}
        rec.update(speed_measured=v, measured_cam_h=args.cam_h, combined=v_comb, pairs=int(good.sum()), static=int((~moving).sum()),
                   pitch_offset_rad=pitch_off, pitch_offset_deg=math.degrees(pitch_off), bootstrap=boot, method="homog",
                   per_pair=[dict(burst=x[3], i=x[4], dt=x[5], speed=x[0], score=x[1], margin=x[2]) for x in flow_speeds])
        if not rec.get("cam_h"):
            rec["speed"] = v
        fsj.write_text(json.dumps(rec, indent=1))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#181820"); ax.set_facecolor("#181820")
        for pr in P: ax.plot(speeds, pr, color="#9a9aa6", lw=0.6, alpha=0.5)
        tt = np.where(np.isfinite(total), total, np.nan); ax.plot(speeds, tt / max(np.nanmax(np.abs(tt)), 1e-6) * np.nanmax(P), color="#69f0ae", lw=2.5, label="all pairs combined (scaled)")
        ax.axvline(v, color="#ffb030", lw=1.5, label=f"walking speed {v:.2f} m/s")
        if boot: ax.axvline(boot, color="#ff5a46", lw=1, ls="--", label=f"Ice Wall bootstrap {boot:.2f} m/s")
        ax.set_xlabel("speed hypothesis (m/s)", color="#9a9aa6"); ax.set_ylabel("floor agreement after warping frame i+1 onto frame i", color="#9a9aa6")
        ax.tick_params(colors="#9a9aa6"); ax.legend(frameon=False, labelcolor="#e6e6ea"); ax.set_title(f"{args.map}: one grey line per W-only frame pair", color="#e6e6ea", fontsize=10)
        plt.savefig(md / "floor_speed.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"-> {md / 'floor_speed.json'}, {md / 'floor_speed.png'};  then  fix_poses.py --map {args.map} --maps-dir {args.maps_dir} --log ...")
        return
    if args.method == "flow":
        if not flow_speeds:
            raise SystemExit("no W-only, no-turn frame pair found")
        sp = np.array([x[0] for x in flow_speeds])
        moving = sp > 0.3
        v = float(np.median(sp[moving])) if moving.any() else 0.0
        q1, q3 = (np.percentile(sp[moving], [25, 75]) if moving.any() else (0, 0))
        cal = md / "calibration.json"
        boot = json.loads(cal.read_text()).get("move_speed") if cal.exists() else None
        print(f"\nwalking speed from the floor flow: {v:.2f} m/s (IQR {q1:.2f}..{q3:.2f}) over {int(moving.sum())} moving W-only pairs "
              f"of {len(sp)} ({int((~moving).sum())} read as not moving)"
              + (f"; the Ice Wall bootstrap said {boot:.2f} m/s (ratio {v / boot:.2f}: the wall is that times the 2.0 m assumed)" if boot else ""))
        (md / "floor_speed.json").write_text(json.dumps(dict(speed=v, iqr=[float(q1), float(q3)], pairs=int(moving.sum()),
                                                              still=int((~moving).sum()), bootstrap=boot, method="flow",
                                                              per_pair=[dict(burst=x[3], i=x[4], dt=x[5], speed=x[0], px=x[1]) for x in flow_speeds]), indent=1))
        print(f"-> {md / 'floor_speed.json'};  then  fix_poses.py --map {args.map} --maps-dir {args.maps_dir} --log ...")
        return
    if not profiles:
        raise SystemExit("no W-only, no-turn frame pair found")
    P = np.array(profiles)
    # each pair votes with its profile shifted to zero mean and unit spread, so no pair dominates
    Z = (P - np.nanmean(P, axis=1, keepdims=True)) / (np.nanstd(P, axis=1, keepdims=True) + 1e-6)
    total = np.nanmean(Z, axis=0); count = np.isfinite(Z).sum(axis=0)
    total = np.where(count >= max(3, 0.5 * len(P)), total, -np.inf)
    k = int(np.argmax(total)); v = float(speeds[k])
    # per-pair agreement: how many pairs have a local peak within 0.4 m/s of v
    agree = 0
    for pr in P:
        kk = int(np.nanargmax(np.where(np.abs(speeds - v) <= 0.4, pr, -np.inf)))
        if np.isfinite(pr[kk]) and pr[kk] >= np.nanmax(pr) - 0.05:
            agree += 1
    cal = md / "calibration.json"
    boot = json.loads(cal.read_text()).get("move_speed") if cal.exists() else None
    print(f"\nwalking speed from the floor: {v:.2f} m/s, from {len(P)} W-only frame pairs across {len(set(l[0] for l in labels))} bursts; "
          f"{agree} of {len(P)} pairs peak there on their own"
          + (f"; the Ice Wall bootstrap said {boot:.2f} m/s (ratio {v / boot:.2f}: the wall's true length is that times the 2.0 m assumed)" if boot else ""))
    (md / "floor_speed.json").write_text(json.dumps(dict(speed=v, pairs=len(P), agree=agree, bootstrap=boot,
                                                          profile=[float(x) if np.isfinite(x) else None for x in total],
                                                          speeds=[float(x) for x in speeds]), indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#181820"); ax.set_facecolor("#181820")
    for pr in P:
        ax.plot(speeds, pr, color="#9a9aa6", lw=0.6, alpha=0.5)
    ax.plot(speeds, np.where(np.isfinite(total), total / max(np.nanmax(np.abs(total)), 1e-6) * np.nanmax(P), np.nan), color="#69f0ae", lw=2.5, label="all pairs combined (scaled)")
    ax.axvline(v, color="#ffb030", lw=1.5, label=f"walking speed {v:.2f} m/s")
    if boot: ax.axvline(boot, color="#ff5a46", lw=1, ls="--", label=f"Ice Wall bootstrap {boot:.2f} m/s")
    ax.set_xlabel("speed hypothesis (m/s)", color="#9a9aa6"); ax.set_ylabel("floor correlation at the implied shift", color="#9a9aa6")
    ax.tick_params(colors="#9a9aa6"); ax.legend(frameon=False, labelcolor="#e6e6ea")
    ax.set_title(f"{args.map}: floor-texture correlation vs walking speed, one grey line per W-only frame pair", color="#e6e6ea", fontsize=10)
    plt.savefig(md / "floor_speed.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"-> {md / 'floor_speed.json'}, {md / 'floor_speed.png'};  then  fix_poses.py --map {args.map} --maps-dir {args.maps_dir} --log ...")


if __name__ == "__main__":
    main()
