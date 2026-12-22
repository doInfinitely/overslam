#!/usr/bin/env python3
"""Level geometry as planes, from the whole passive recording.

  py -3.12 plane_model.py --map kingsrow2            # every burst with saved frames
  py -3.12 fly_planes.py --map kingsrow2             # fly through the result

For each burst: the planes of its view (plane_view.py: ramp finder on the
DepthAnything map, per-pixel assignment, fusion), made metric through the
frame's floor line, then each plane's distance is corrected from the flow
depth of its own textured pixels (metric where there is texture; the floor
line's affine is only exact on the floor and drifts by 1.5x or more off
it).  Planes are kept only when they are in front of the camera and not far
(median depth below --d-max; DepthAnything is unreliable far out and can
even come out behind the camera).  Each kept plane becomes a sheet
of small quads: the image is tiled in --block px squares, every tile inside
the plane's region is unprojected onto the plane (not onto the noisy depth),
coloured by the frame, and moved into the world with the burst pose.

Across bursts, planes that are the same surface are merged: both within
--merge-span bursts of each other, normals within --merge-deg, each one's
centre within --merge-dist of the other's plane, and their sheets within
--merge-gap of touching.  A merged surface is then rasterised: every
member's tiles are splatted into one --cell grid on the consensus plane and
the grid is re-emitted as a single layer of quads with averaged colours, so
overlapping bursts become one surface instead of coplanar sheets fighting.

Metric for walls: DepthAnything's raw value is affine in inverse depth
within one surface, but floor and walls follow different lines: the same
raw value is 10–15 % farther on a wall.  The correction is one multiplier
per burst on the floor line's slope, the robust median over the floor-
contact walls' pixels of (true inverse depth) / (floor-line inverse depth),
with outliers of that ratio rejected first.  Every depth-placed plane in the
burst is converted with the corrected line.  A burst with no usable contact
wall uses --wall-slope, the typical ratio.  The flow depth is not used (too
noisy); --flow-scale re-enables the old per-plane flow correction.

Walls are placed by geometry whenever they can be.  First choice: the
line where the wall meets the floor.  Back-projected onto the floor plane
it is a straight line whose direction is the wall's heading and whose
distance from the camera is the wall's distance, no depth scale involved
(quality "contact").  Second choice, when no floor contact is visible: the
heading from the vanishing point of the wall's own horizontal edges, with
the depth-based distance (quality "lines").  Last: the DepthAnything plane
as fitted (quality "depth").  Exact walls outweigh depth-only ones when
surfaces are merged, and fit_walk.py pins the path to them.

When keyframes disagree about a wall, the keyframe that stood closer to it
wins (closer_view_veto): every wall tile is projected into each keyframe
whose camera was nearer to that tile than the keyframe that made it; if the
nearer keyframe's own surface along that ray lies well beyond the tile, it
looked straight through the claimed wall, and the tile is contradicted.  A
wall with most of its witnessed tiles contradicted is dropped, otherwise
only those tiles are.

Two keyframes that both have a wall and place it differently used to become
two walls unless they agreed to 0.3 m (0.9 m with a depth-only side): the
same facade stood twice, a metre or three apart, for every wall the merge
did reconcile.  Walls now pair by what makes them the same wall
(match_walls): parallel within --merge-deg, footprints overlapping when one
is looked at along the other's normal, and at most --merge-reach apart.  A
merged surface takes the plane of its best-placed member, quality first and
nearer camera second, and the other members' tiles are re-projected onto it
along their own cameras' lines of sight, so a wrong depth is corrected
where the view actually saw the wall.  fit_walk.py matches with the same
function, so the exact pairs the merge reconciles are also the pose
constraints.

Floaters (find_floaters): a depth-placed sheet whose perimeter is almost
all air (no other plane's tiles within --float-touch of most of its edge
tiles) is usually a mirage, something farther back that DepthAnything drew
too close for lack of grounding.  Rays from its camera through its tiles
are followed behind it; if within --float-max-back times its distance they
land on a roughly parallel plane's footprint and the colours along those
rays agree (the sheet's own tile colours against the farther plane's at
the hits), the sheet is a floater: it joins that plane's surface and, since
it can never be the surface's best member, its tiles are re-projected onto
the farther plane along the rays, putting its appearance where it belongs.

The floor is special: DepthAnything gives the floor a different offset
than the walls, so one affine cannot serve both.  Planes whose pixels are
mostly floor-line inliers are therefore laid exactly on the floor, level,
--cam-h below the camera (y = 0 with the default flat floor), by
intersecting their tile rays with that plane.  Everything else uses the
frame's affine with its shift capped at the far end of the frame, and the
flow-depth correction.

Heights: by default every burst's camera is put --cam-h above y = 0
(--flat-floor), because the recording's vertical tracker drifted by up to
40 cm inside a flat room; --tracker-y uses the recorded heights instead.
Note the horizontal pose drift of this recording: distant bursts disagree
by metres, which is why merging only looks at neighbouring bursts.

Writes maps/<map>/planes_world.npz (quads, colours, plane ids, bursts,
planes), planes_world.ply (view-ply.py shows it; solids/ground overlays
are unrelated) and planes_topdown.png.  Per-burst work is cached in
maps/<map>/planes_cache/ and reused unless --rebuild or the fit settings
change.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import carto_geom as G
import plane_view as PV

PALETTE = PV.PALETTE


def cam_to_world(Xc, yaw, pitch, cam_pos=(0.0, 0.0, 0.0)):
    """OpenCV camera points (x right, y down, z forward) → world (x east,
    y up, z north) for a camera at cam_pos yawed (right turn positive) and
    pitched (up positive).  Same rotation as carto_geom.unproject_uvd."""
    Xc = np.asarray(Xc, np.float64)
    x, y, z = Xc[..., 0], -Xc[..., 1], Xc[..., 2]
    cp, sp = math.cos(pitch), math.sin(pitch)
    yc = y * cp + z * sp
    zc = -y * sp + z * cp
    cy, sy = math.cos(yaw), math.sin(yaw)
    xw = x * cy + zc * sy
    zw = -x * sy + zc * cy
    out = np.stack([xw, yc, zw], axis=-1)
    return out + np.asarray(cam_pos, np.float64)


def world_to_cam(Xw, yaw, pitch, cam_pos=(0.0, 0.0, 0.0)):
    """Inverse of cam_to_world: world points → OpenCV camera frame."""
    X = np.asarray(Xw, np.float64) - np.asarray(cam_pos, np.float64)
    cy, sy = math.cos(yaw), math.sin(yaw)
    x = X[..., 0] * cy - X[..., 2] * sy
    zc = X[..., 0] * sy + X[..., 2] * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    y = X[..., 1] * cp - zc * sp
    z = X[..., 1] * sp + zc * cp
    return np.stack([x, -y, z], axis=-1)


def to_world(rec, pose, args, depth_scale=1.0):
    """Camera-frame cache record → world-space record for this pose.  Planes
    placed by depth (quality 0/1) are scaled about the camera by depth_scale
    (fit_walk.py's per-burst estimate); floor and contact walls are exact."""
    cam_pos = np.array([pose[0], args.cam_h + float(pose[1]), pose[2]])       # pose y = floor height under the camera
    yaw, pitch = float(pose[3]), float(pose[4])
    qc = rec["quads_cam"].astype(np.float64)
    if depth_scale != 1.0:
        qual = rec["planes_cam"][:, 5] if rec["planes_cam"].shape[1] > 5 else np.zeros(len(rec["planes_cam"]))
        scaled = qual[rec["pid"]] < 2
        qc = qc.copy(); qc[scaled] *= depth_scale
    quads = cam_to_world(qc, yaw, pitch, cam_pos).astype(np.float32)
    planes = []
    for i, pl in enumerate(rec["planes_cam"]):
        n = cam_to_world(pl[:3], yaw, pitch)
        q = quads[rec["pid"] == i]
        cent = q.reshape(-1, 3).mean(0)
        if n @ (cent - cam_pos) < 0:
            n = -n
        base_rel = pl[7] if len(pl) > 7 else np.nan                 # base (wall) or level (floor) height above the camera's floor
        planes.append([n[0], n[1], n[2], float(n @ cent), cent[0], cent[1], cent[2], pl[3], pl[4],
                       pl[5] if len(pl) > 5 else 0.0, pl[6] if len(pl) > 6 else np.nan, float(i),
                       float(pose[1]) + base_rel if np.isfinite(base_rel) else np.nan])
    return dict(quads=quads, cols=rec["cols"], pid=rec["pid"], planes=np.array(planes, np.float64),
                burst=rec["burst"], cam=cam_pos, yaw=np.float64(yaw), pitch=np.float64(pitch))


def level_frame(pitch):
    """M with X_level = M · X_cam: OpenCV camera (x right, y down, z forward)
    to a level, yaw-free frame (x right, y up, z forward) for this pitch."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([[1.0, 0.0, 0.0], [0.0, -cp, sp], [0.0, sp, cp]])


def floor_contact_plane(region, floor_mask, Ki, pitch, cam_h, min_pts=25, min_span=1.0, tol=0.15, max_dist=15.0):
    """Wall plane from where it meets the floor (a level plane cam_h below the camera).
    Returns (n_cam, d, info) or None; info has the contact's median distance."""
    import cv2
    near = cv2.dilate(floor_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ys, xs = np.nonzero(region & near)
    if len(xs) < min_pts:
        return None
    M = level_frame(pitch)
    rays = np.stack([xs, ys, np.ones(len(xs))], -1).astype(np.float64) @ Ki.T
    dirs = rays @ M.T                                    # level frame, y up
    down = dirs[:, 1] < -1e-3
    if down.sum() < min_pts:
        return None
    t = -cam_h / dirs[down, 1]
    P = dirs[down] * t[:, None]
    P2 = P[:, [0, 2]]
    dist = np.linalg.norm(P2, axis=1)
    keep = (dist > 0.8) & (dist < max_dist)
    P2 = P2[keep]
    if len(P2) < min_pts:
        return None
    # robust 2-D line: RANSAC on point pairs, then refit on inliers
    rng = np.random.default_rng(0)
    best = (0, None)
    for _ in range(200):
        i, j = rng.choice(len(P2), 2, replace=False)
        u = P2[j] - P2[i]
        if np.linalg.norm(u) < 0.3:
            continue
        u /= np.linalg.norm(u); nrm = np.array([-u[1], u[0]])
        r = np.abs((P2 - P2[i]) @ nrm)
        k = int((r < tol).sum())
        if k > best[0]:
            best = (k, (P2[i], nrm))
    if best[1] is None or best[0] < min_pts or best[0] < 0.6 * len(P2):
        return None
    p0, nrm = best[1]
    inl = np.abs((P2 - p0) @ nrm) < tol
    Q = P2[inl]; c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    u = vt[0]; nrm = np.array([-u[1], u[0]])
    if nrm @ c < 0:
        nrm = -nrm                                       # normal points away from the camera
    span = float((Q @ u).max() - (Q @ u).min())
    if span < min_span:
        return None
    d = float(nrm @ c)
    n_level = np.array([nrm[0], 0.0, nrm[1]])
    n_cam = M.T @ n_level
    return n_cam, d, dict(n_pts=int(inl.sum()), span=span, rms=float(np.sqrt(np.mean(((Q - c) @ nrm) ** 2))),
                          dist=float(np.median(np.linalg.norm(Q, axis=1))), h=float(cam_h))


def lines_heading(segs, region, K, pitch, min_inl=15, min_share=0.4):
    """Wall heading from the vanishing point of its horizontal edges.  Returns
    the level-frame unit normal (x, 0, z) or None.  segs: LSD segments (N,4)."""
    if segs is None or len(segs) == 0:
        return None
    mx = (segs[:, 0] + segs[:, 2]) / 2; my = (segs[:, 1] + segs[:, 3]) / 2
    H, W = region.shape
    inside = region[np.clip(my.astype(int), 0, H - 1), np.clip(mx.astype(int), 0, W - 1)]
    S = segs[inside]
    if len(S) < min_inl:
        return None
    Ki = np.linalg.inv(K)
    a = (Ki @ np.c_[S[:, :2], np.ones(len(S))].T).T
    b = (Ki @ np.c_[S[:, 2:], np.ones(len(S))].T).T
    m = (a + b) / 2
    w = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    M = level_frame(pitch)
    xhat = M.T @ np.array([1.0, 0.0, 0.0]); h = M.T @ np.array([0.0, 0.0, 1.0])   # level axes in camera coords

    def misfit(d):
        tov = d[None, :2] * m[:, 2:3] - m[:, :2] * d[2]
        sd = b[:, :2] - a[:, :2]
        c = np.abs((tov * sd).sum(1)) / (np.linalg.norm(tov, axis=1) * np.linalg.norm(sd, axis=1) + 1e-12)
        return np.degrees(np.arccos(np.clip(c, 0, 1)))
    best = (0.0, None, None)
    for th in np.arange(0, 180, 0.5):
        d = math.cos(math.radians(th)) * xhat + math.sin(math.radians(th)) * h
        ok = misfit(d) < 1.5
        sc = float(w[ok].sum())
        if sc > best[0]:
            best = (sc, th, ok)
    sc, th, ok = best
    if ok is None or ok.sum() < min_inl or sc < min_share * w.sum():
        return None
    # the wall's horizontal direction in the level frame is (cos th, 0, sin th); its normal is perpendicular
    return np.array([-math.sin(math.radians(th)), 0.0, math.cos(math.radians(th))])


def stereo_digest(path):
    """Content hash of a keyframe's stereo.npz (0 when there is none): the cache signature
    must survive the file being copied between machines and drives (exFAT rounds mtimes
    to 2 s), so it keys on the bytes, not the time."""
    import hashlib
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]
    except FileNotFoundError:
        return 0


def cache_sig(md, b, args):
    """What the per-keyframe cache entry depends on: the detection settings, the camera
    height and the stereo points.  A different signature means a rebuild (15-40 s per
    keyframe; rebuild_cache.py does them in parallel)."""
    sp0 = md / "frames" / f"burst_{b:04d}" / "stereo.npz"
    sig = dict(tol=args.tol, fuse=args.fuse, share=args.fuse_share, block=args.block, res=args.res,
               d_max=args.d_max, fov=args.fov, min_px=args.min_px,
               flow=args.flow_scale, wall_slope=args.wall_slope, cam_h=round(float(args.cam_h), 4),
               cvp=args.contact_vp_deg, st=(0 if args.no_stereo else stereo_digest(sp0)),
               smin=args.stereo_min, ssp=args.stereo_spread, sstrong=args.stereo_strong,
               cmax=args.contact_max, cmin=args.contact_min_pts, v=22)
    dense_file = md / "frames" / f"burst_{b:04d}" / "stereo_dense.npz"
    if dense_file.exists() and not getattr(args, "no_dense", False):
        sig.update(dense=stereo_digest(dense_file), dv=2)           # only maps that have dense depth get a new signature; the others keep their caches
    recon_file = md / "frames" / f"burst_{b:04d}" / "da_recon.npz"
    if recon_file.exists():
        sig.update(recon=stereo_digest(recon_file))                 # likewise for a reconciled depth
    if getattr(args, "splat_depth", False):
        sd_file = md / "splat_depth" / f"burst_{b:04d}.npz"
        sig.update(splat=stereo_digest(sd_file) if sd_file.exists() else "missing", nc=bool(args.no_contact), nl=bool(args.no_lines), sdv=3)
    return json.dumps(sig)


def cache_hit(md, b, args):
    """True when burst_planes would read this keyframe from the cache instead of rebuilding."""
    cache = md / "planes_cache" / f"burst_{b:04d}.npz"
    if args.rebuild or not cache.exists():
        return False
    try:
        z = np.load(cache, allow_pickle=False)
        return str(z["sig"]) == cache_sig(md, b, args)
    except Exception:
        return False


def burst_planes(md, b, pose, args, log=print, depth_scale=1.0):
    """Planes of one burst as world-space quads.  The camera-frame geometry
    is cached; the pose is applied on load, so a new path costs seconds."""
    cache = md / "planes_cache" / f"burst_{b:04d}.npz"
    G.SPLAT_DEPTH = bool(getattr(args, "splat_depth", False))
    sig = cache_sig(md, b, args)
    if cache.exists() and not args.rebuild:
        z = np.load(cache, allow_pickle=False)
        if str(z["sig"]) == sig:
            return to_world({k: z[k] for k in z.files if k != "sig"}, pose, args, depth_scale)
    view = PV.View(md, b, args.fov, args.res, False, args.cam_h)
    view.detect(args.tol, work=args.work, n_max=args.max_planes, log=lambda s: None)
    groups, owner = view.fusion.run(args.fuse, args.fuse_share)
    pitch = float(pose[4])                  # geometry is kept in the camera frame
    K = view.K; Ki = np.linalg.inv(K)
    lab = view.lab
    H, W = lab.shape
    owned_px = G.splat_owned(md, b, (H, W)) if G.SPLAT_DEPTH else None
    frame = cv2.cvtColor(cv2.resize(cv2.imread(view.frame_path), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    # metric anchor: flow depth on textured pixels (half res), HUD/weapon masked
    flow = None
    if args.flow_scale:
        z = np.load(md / "frames" / f"burst_{b:04d}" / "depth.npz")
        flow_full = z["depth"].astype(np.float32)
        # only trust the flow depth when it passes the floor test itself
        if G.fit_floor_metric(flow_full, view.K_full, args.cam_h, 8, pitch=pitch) is None:
            flow = None
        else:
            flow = cv2.resize(flow_full, (W, H), interpolation=cv2.INTER_NEAREST)
    if flow is not None:
        gs = cv2.resize(view.gray, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        tex = cv2.resize(G.texture_strength(gs), (W, H), interpolation=cv2.INTER_NEAREST) > 12
        flow = np.where(tex & view.valid & np.isfinite(flow) & (flow > 0.5) & (flow < 1.5 * args.d_max), flow, np.nan)
    # floor-line inliers at working resolution: planes made mostly of them are THE floor
    floor_px = np.zeros((H, W), bool)
    fit = G.fit_floor_disparity(G.apply_da_recon(md, b, np.load(md / "frames" / f"burst_{b:04d}" / "depth.npz")["da_raw"].astype(np.float32)),
                                view.K_full, args.cam_h, 8, pitch=pitch)
    if fit is not None:
        r_in = fit["rows"][fit["inlier"]]; c_in = fit["cols"][fit["inlier"]]
        Hf, Wf = fit["rows"].max() + 8, fit["cols"].max() + 8
        full = np.zeros((int(Hf), int(Wf)), np.uint8); full[r_in, c_in] = 1
        full = cv2.dilate(full, np.ones((9, 9), np.uint8))
        floor_px = cv2.resize(full, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    # the floor plane in the camera frame (OpenCV, y down): y_cam = cam_h after undoing the pitch
    cp_, sp_ = math.cos(pitch), math.sin(pitch)
    # world y = -y_cam*cos p + z_cam*sin p + cam_h, so the floor (y = 0) is
    # y_cam*cos p - z_cam*sin p = cam_h in the y-down camera frame
    n_floor_cam = np.array([0.0, cp_, -sp_])
    d_floor_cam = args.cam_h
    # which groups are the floor (needed before the walls look for their contact line)
    floor_groups = set()
    for rep_, members in groups.items():
        region = np.isin(lab, list(members))
        ov = (region & floor_px).sum()
        if floor_px.any() and region.sum() >= args.min_px and (ov >= 0.5 * floor_px.sum() or ov >= 0.6 * region.sum()):
            floor_groups.add(rep_)
    floor_mask = np.isin(lab, [k for r_ in floor_groups for k in groups[r_]]) if floor_groups else np.zeros_like(lab, bool)
    # binocular points of this keyframe (stereo_points.py): metric depth that owes nothing to DepthAnything
    stereo = None
    sp = md / "frames" / f"burst_{b:04d}" / "stereo.npz"
    if sp.exists() and not args.no_stereo:
        zs = np.load(sp, allow_pickle=False)
        if len(zs["xc"]) >= 8:
            su = np.round(zs["uv"][:, 0] * (W / float(view.K_full[0, 2] * 2))).astype(int)
            sv = np.round(zs["uv"][:, 1] * (H / float(view.K_full[1, 2] * 2))).astype(int)
            okp = (su >= 0) & (su < W) & (sv >= 0) & (sv < H)
            stereo = dict(xc=zs["xc"][okp].astype(np.float64), u=su[okp], v=sv[okp])
    # dense_stereo.py's depth from the stream frames around the keyframe: metric points by the thousand, kept apart from
    # the SIFT ones because they only count for a region they actually cover (every 2nd pixel at 480 wide = about
    # (W/480)^2 * 4 work pixels each)
    stereo_dense = None; dense_px = 1.0
    if not args.no_stereo and not getattr(args, "no_dense", False):
        from dense_stereo import load_dense_points
        stereo_dense = load_dense_points(md, b, W, H); dense_px = 4.0 * (W / 480.0) ** 2
    # pavements and kerbs: level planes within 0.4 m of the floor also count as
    # floor for the contact test (a building stands on the pavement, not the road).
    # Each floor-like group remembers how far below the camera it lies: the main floor
    # cam_h exactly; a pavement by its triangulated points when it has them, else by
    # DepthAnything.  A wall's contact line is back-projected onto the level it touches.
    M_lv = level_frame(pitch)
    floor_like = [(floor_mask.copy(), float(args.cam_h))]
    level_h = {}                                   # group -> height below the camera (level planes)
    for rep_, members in groups.items():
        if rep_ in floor_groups:
            level_h[rep_] = float(args.cam_h); continue
        p_, n_, d_ = view.fusion.params(members)
        n_lv = M_lv @ n_
        if abs(n_lv[1]) > 0.9 and d_ > 0:
            # height of that plane under the camera: along world-down the distance is d_/|n·down|
            h_ = d_ / max(abs(float(n_ @ n_floor_cam)), 1e-6)
            src_h = "DA"
            if stereo is not None:
                reg_ = np.isin(lab, list(members))
                sel_ = reg_[stereo["v"], stereo["u"]]
                if sel_.sum() >= 8:
                    y_lv = (stereo["xc"][sel_] @ M_lv.T)[:, 1]            # level frame, y up: floor points are negative
                    hs = -np.median(y_lv); mad = float(np.median(np.abs(-y_lv - hs)))
                    if hs > 0.2 and mad < 0.12:
                        h_ = float(hs); src_h = f"stereo({int(sel_.sum())})"
            level_h[rep_] = (h_, src_h)
            if abs(h_ - args.cam_h) < 0.4:
                m_ = np.isin(lab, list(members))
                floor_mask |= m_
                floor_like.append((m_, float(h_)))
    segs = None
    if not args.no_lines:
        try:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
            segs = lsd.detect(view.gray)[0].reshape(-1, 4)
            L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
            ang = (np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) + 90) % 180 - 90
            segs = segs[(L >= 14) & (np.abs(ang) < 70)]
        except Exception:
            segs = None
    M_level = level_frame(pitch)
    quality_count = {"contact": 0, "stereo": 0, "lines": 0, "depth": 0}
    yy_px, xx_px = np.mgrid[0:H, 0:W]
    near_k = np.ones((7, 7), np.uint8)
    floor_like_near = [(cv2.dilate(m_.astype(np.uint8), near_k) > 0, h_) for m_, h_ in floor_like]

    def contact_level(region):
        """Height below the camera of the floor-like surface this region touches most."""
        best_n, best_h = 0, float(args.cam_h)
        for near_, h_ in floor_like_near:
            n_ = int((region & near_).sum())
            if n_ > best_n:
                best_n, best_h = n_, h_
        return best_h

    def stereo_fit(region, n_default, upright):
        """Plane through the triangulated points inside the region: (n, d, n_pts, spread) or None.
        Heading from the region's own edges when upright, else from the points when they
        spread in two directions, else DepthAnything's."""
        Xs = np.zeros((0, 3)); n_pts = 0
        if stereo is not None:
            sel_s = region[stereo["v"], stereo["u"]]; Xs = stereo["xc"][sel_s]; n_pts = int(sel_s.sum())
        dense_used = False
        if stereo_dense is not None:
            sel_d = region[stereo_dense["v"], stereo_dense["u"]]
            if sel_d.sum() >= 150 and sel_d.sum() * dense_px >= 0.15 * region.sum():     # the points must cover the region, not just touch it
                Xs = np.vstack([Xs, stereo_dense["xc"][sel_d]]); n_pts += int(sel_d.sum()); dense_used = True
        if n_pts < args.stereo_min:
            return None
        n_s = None
        if dense_used:
            # covered by triangulated points: they give the normal too (DepthAnything's and the line heading both tilt)
            c_s = Xs.mean(0); _, sv_, vt_ = np.linalg.svd(Xs - c_s, full_matrices=False)
            if sv_[1] > 3.0 * sv_[2] and sv_[1] > 0.5:
                n_s = vt_[2]
                for _ in range(2):                                   # robust refit: the plane through the points within 10% of its distance
                    if float(n_s @ c_s) < 0:
                        n_s = -n_s
                    d0 = float(np.median(Xs @ n_s)); inl = np.abs(Xs @ n_s - d0) < 0.1 * max(d0, 0.5)
                    if inl.sum() < 50:
                        break
                    c_s = Xs[inl].mean(0); _, sv2, vt2 = np.linalg.svd(Xs[inl] - c_s, full_matrices=False)
                    if sv2[1] > 3.0 * sv2[2] and sv2[1] > 0.5:
                        n_s = vt2[2]
        if n_s is None and upright and segs is not None:
            n_l = lines_heading(segs, region, K, pitch)
            if n_l is not None:
                n_s = M_level.T @ n_l
        if n_s is None and n_pts >= 20:
            c_s = Xs.mean(0); _, sv_, vt_ = np.linalg.svd(Xs - c_s, full_matrices=False)
            if sv_[1] > 3.0 * sv_[2] and sv_[1] > 0.5:
                n_s = vt_[2]
        if n_s is None:
            n_s = n_default.copy()
        if float(n_s @ Xs.mean(0)) < 0:
            n_s = -n_s
        offs = Xs @ n_s
        d_s = float(np.median(offs))
        spread = float(np.median(np.abs(offs - d_s))) / max(d_s, 1e-6)
        if d_s <= 0.3 or spread >= args.stereo_spread:
            return None
        return n_s, d_s, n_pts, spread
    # pass 1: which planes touch the floor, and the walls' own raw -> 1/z line
    contact = {}
    pairs_raw, pairs_inv = [], []
    for rep_, members in groups.items():
        if rep_ in floor_groups or args.no_contact:
            continue
        region = np.isin(lab, list(members))
        if region.sum() < args.min_px:
            continue
        p_, n_, d_ = view.fusion.params(members)
        n_level = M_level @ n_
        if abs(n_level[1]) >= 0.8:
            continue
        ex = floor_contact_plane(region, floor_mask, Ki, pitch, contact_level(region), min_pts=args.contact_min_pts, max_dist=args.contact_max)
        if ex is None:
            continue
        contact[rep_] = ex
        ys_, xs_ = np.nonzero(region)
        pick = np.linspace(0, len(xs_) - 1, min(1500, len(xs_))).astype(int)
        r_ = np.stack([xs_[pick], ys_[pick], np.ones(len(pick))], -1).astype(np.float64) @ Ki.T
        den_ = r_ @ ex[0]
        okd = den_ > 1e-6
        t_ = ex[1] / den_[okd] * r_[okd, 2]
        pairs_raw.append(view.q[ys_[pick][okd], xs_[pick][okd]].astype(np.float64)); pairs_inv.append(1.0 / t_)
    a_w, b_w, metric_w = None, None, ""
    if pairs_raw and sum(len(v_) for v_ in pairs_raw) >= 300:
        X_ = np.concatenate(pairs_raw); Y_ = np.concatenate(pairs_inv)
        base = (X_ - view.b0) / view.a0                      # the floor line's inverse depth
        okp = np.isfinite(X_) & np.isfinite(Y_) & (Y_ > 0) & (base > 0.02)
        ratio = Y_[okp] / base[okp]
        if len(ratio) >= 300:
            k = float(np.median(ratio))
            mad = float(np.median(np.abs(ratio - k))) * 1.4826 + 1e-6
            inl_ = np.abs(ratio - k) < max(3 * mad, 0.05 * k)
            if inl_.sum() >= 300 and inl_.mean() >= 0.5:
                k = float(np.median(ratio[inl_]))
                a_w, b_w = view.a0 / k, view.b0
                metric_w = f"walls' slope x{k:.2f} from {len(contact)} contact wall(s), {len(ratio)} px, {inl_.mean() * 100:.0f}% within the ratio band"
    if a_w is None:
        a_w, b_w = view.a0 / args.wall_slope, view.b0
        metric_w = (f"floor line x slope {args.wall_slope:.2f} "
                    + ("(no contact wall)" if not contact else f"({len(contact)} contact wall(s) but their line was rejected)"))
    B = args.block
    hb, wb = H // B, W // B
    # tile centres and corners in pixels
    cu = (np.arange(wb) + 0.5) * B; cv_ = (np.arange(hb) + 0.5) * B
    gy, gx = np.meshgrid(cv_, cu, indexing="ij")
    centres = np.stack([gx, gy, np.ones_like(gx)], -1) @ Ki.T            # rays of tile centres
    quads, cols, pid, planes, notes = [], [], [], [], []
    drops = {"small": 0, "behind": 0, "far": 0}
    for gi, (rep, members) in enumerate(groups.items()):
        p, n, d = view.fusion.params(members)
        region = np.isin(lab, list(members))
        if region.sum() < args.min_px:
            drops["small"] += 1; continue
        # the floor: holds most of the floor-line inliers (the floor fit's own
        # candidate grid leaves out the whole lower-right quadrant, so the
        # plane's region can be much bigger than the inlier set), or is
        # mostly made of them (a second floor fragment)
        is_floor = rep in floor_groups
        quality = 0; scale_hint = np.nan; stereo_note = ""; base_rel = np.nan
        if is_floor:
            n, d = n_floor_cam, d_floor_cam; quality = 3; base_rel = 0.0
        else:
            n_level = M_level @ n
            upright = abs(n_level[1]) < 0.35
            exact = contact.get(rep)
            if exact is not None and segs is not None:
                # the wall's own horizontal edges overrule a contact line that disagrees
                # with them: a region fused from two walls gets its only floor contact
                # from the far one and would take that wall's heading (kingsrow3 kf31:
                # the poster wall faces the camera, its contact patch was the building
                # by the statue, 85 degrees off)
                n_vp = lines_heading(segs, region, K, pitch)
                if n_vp is not None:
                    n_ex_level = M_level @ exact[0]
                    off = math.degrees(math.acos(min(1.0, abs(float(n_vp @ n_ex_level)) / max(np.linalg.norm(n_ex_level), 1e-9))))
                    if off > args.contact_vp_deg:
                        drops["contact_vs_lines"] = drops.get("contact_vs_lines", 0) + 1
                        exact = None
            # where DepthAnything (through the walls' own line) puts this plane: the fallback,
            # and the reference for this keyframe's depth-scale hint
            n_da, d_da = PV.plane_from_ramp(p, a_w, b_w, K)
            n_level_da = M_level @ n_da
            upright = abs(n_level_da[1]) < 0.35
            ys_c, xs_c = np.nonzero(region)
            ray_c = Ki @ np.array([float(np.median(xs_c)), float(np.median(ys_c)), 1.0])

            def along_centre(n_, d_):
                den_ = float(ray_c @ n_)
                return d_ / den_ if abs(den_) > 1e-6 else np.nan

            t_da = along_centre(n_da, d_da)
            st = stereo_fit(region, n_da, upright)
            strong = st is not None and st[2] >= args.stereo_strong
            if strong:
                # enough triangulated points: they place the wall (metric, no floor assumption).
                # A contact line then measures the height of the floor the wall stands on,
                # relative to the floor under the camera (a pavement +0.15, a landing +1.2, ...)
                n, d = st[0], st[1]; quality = 2; stereo_note = f" stereo({st[2]})"
                if exact is not None:
                    near = cv2.dilate(floor_mask.astype(np.uint8), near_k) > 0
                    ys_b, xs_b = np.nonzero(region & near)
                    if len(xs_b) >= 10:
                        rays_b = np.stack([xs_b, ys_b, np.ones(len(xs_b))], -1).astype(np.float64) @ Ki.T
                        den_b = rays_b @ n
                        okb = den_b > 1e-6
                        if okb.sum() >= 10:
                            Xb = rays_b[okb] * (d / den_b[okb])[:, None]
                            y_lv = (Xb @ M_level.T)[:, 1]                          # level frame, y up, camera at 0
                            base_rel = float(np.median(y_lv)) + float(args.cam_h)
                            if abs(base_rel) < 0.08:
                                base_rel = 0.0
                            stereo_note += f" base{base_rel:+.2f}"
                elif not upright:
                    nl_s = M_level @ n
                    if abs(float(nl_s[1])) > 0.7:                        # the plane's height on the camera's vertical, relative to the camera's floor
                        base_rel = float(args.cam_h) + d / float(nl_s[1])
                t_st = along_centre(n, d)
                if np.isfinite(t_da) and np.isfinite(t_st) and t_da > 0 and t_st > 0:
                    scale_hint = float(t_st / t_da)
            elif exact is not None:
                n, d, _info = exact; quality = 2
                base_rel = float(args.cam_h) - float(_info.get("h", args.cam_h))        # the level the contact was back-projected onto
                t_ex = along_centre(n, d)
                if np.isfinite(t_da) and np.isfinite(t_ex) and t_da > 0 and t_ex > 0:
                    scale_hint = float(t_ex / t_da)
            else:
                n, d = n_da, d_da; n_level = n_level_da
                if d <= 0:
                    drops["behind"] += 1; continue
                if st is not None:
                    # fewer points, but enough to fix the distance
                    n, d = st[0], st[1]; quality = 2; stereo_note = f" stereo({st[2]})"
                    t_st = along_centre(n, d)
                    if np.isfinite(t_da) and np.isfinite(t_st) and t_da > 0 and t_st > 0:
                        scale_hint = float(t_st / t_da)
                if quality != 2 and upright:
                    n_l = lines_heading(segs, region, K, pitch)
                    if n_l is not None:
                        # keep the depth plane's centre, turn it to the lines' heading
                        rays_c = np.stack([xx_px[region], yy_px[region], np.ones(int(region.sum()))], -1)[::17].astype(np.float64) @ Ki.T
                        den_c = rays_c @ n
                        okc = den_c > 1e-6
                        if okc.sum() >= 10:
                            Xc_c = rays_c[okc] * (d / den_c[okc])[:, None]
                            n_new = M_level.T @ n_l
                            if n_new @ Xc_c.mean(0) < 0:
                                n_new = -n_new
                            n, d = n_new, float(n_new @ Xc_c.mean(0)); quality = 1
                if not upright and not np.isfinite(base_rel):
                    nl_ = M_level @ n
                    if abs(float(nl_[1])) > 0.7 and d > 0:
                        lh = level_h.get(rep)
                        if isinstance(lh, tuple):
                            base_rel = float(args.cam_h) - lh[0]           # pavement height (stereo when it had points)
                        else:
                            base_rel = float(args.cam_h) + d / float(nl_[1])
        scale_note = " floor" if is_floor else ({2: " contact", 1: " lines", 0: ""}[quality] if not stereo_note else stereo_note)
        if quality == 2 and np.isfinite(scale_hint):
            scale_note += f"(DA x{scale_hint:.2f})"
        if not is_floor:
            quality_count["stereo" if stereo_note else {2: "contact", 1: "lines", 0: "depth"}[quality]] += 1
        if G.SPLAT_DEPTH and not is_floor and quality == 0:
            quality = 2                                             # the splat's depth is metric and shared: a depth-placed sheet is exact
        if flow is not None and not is_floor and quality == 0:
            sel = region & np.isfinite(flow)
            if sel.sum() >= 150:
                ys_, xs_ = np.nonzero(sel)
                pick = np.linspace(0, len(xs_) - 1, min(3000, len(xs_))).astype(int)
                r_ = np.stack([xs_[pick], ys_[pick], np.ones(len(pick))], -1) @ Ki.T
                den_ = r_ @ n
                zp = np.where(den_ > 1e-6, d / den_ * r_[:, 2], np.nan)
                ratio = flow[ys_[pick], xs_[pick]] / zp
                ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
                if len(ratio) >= 100:
                    q1, q2, q3 = np.percentile(ratio, [25, 50, 75])
                    # a consistent, plausible ratio moves the plane; an implausible
                    # one (flow garbage on a textureless wall) is ignored, not clamped
                    if (q3 - q1) / q2 < 0.6 and 0.5 <= q2 <= 2.0:
                        d *= float(q2); scale_note = f" x{q2:.2f}"
        # tiles mostly inside the region (with splat depth: inside the part of it this keyframe owns, so a surface
        # is tiled once across the map while every keyframe's plane is still fitted on all it saw of it)
        region_t = region if owned_px is None else (region & owned_px)
        cover = cv2.resize(region_t.astype(np.float32), (wb, hb), interpolation=cv2.INTER_AREA) >= 0.5
        if not cover.any():
            drops["small"] += 1; continue
        den = centres @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(den > 1e-6, d / den, np.nan)
        zc = t * centres[..., 2]
        dist = np.abs(t) * np.linalg.norm(centres, axis=-1)
        ok = cover & np.isfinite(zc) & (zc > 0.2) & (dist < args.d_max)
        if np.mean(np.isfinite(zc[cover]) & (zc[cover] > 0)) < 0.8:
            drops["behind"] += 1; continue
        if ok.sum() < 4 or np.nanmedian(zc[cover]) > args.d_max:
            drops["far"] += 1; continue
        ys, xs = np.nonzero(ok)
        corners_px = np.stack([np.stack([xs * B, ys * B], -1), np.stack([(xs + 1) * B, ys * B], -1),
                               np.stack([(xs + 1) * B, (ys + 1) * B], -1), np.stack([xs * B, (ys + 1) * B], -1)], 1).astype(np.float64)
        rays = np.concatenate([corners_px, np.ones((*corners_px.shape[:2], 1))], -1) @ Ki.T    # (N,4,3)
        dn = rays @ n
        tt = d / np.where(np.abs(dn) > 1e-6, dn, np.nan)
        Xc = rays * tt[..., None]
        good = np.all(np.isfinite(tt) & (tt > 0) & (np.linalg.norm(Xc, axis=-1) < 1.15 * args.d_max), axis=1)
        if good.sum() < 4:
            drops["far"] += 1; continue
        Xq = Xc[good]
        small = cv2.resize(frame, (wb, hb), interpolation=cv2.INTER_AREA)
        c = small[ys[good], xs[good]]
        quads.append(Xq.astype(np.float32)); cols.append(c.astype(np.uint8))
        pid.append(np.full(len(Xq), len(planes), np.int32))
        e1 = Xq[:, 1] - Xq[:, 0]; e2 = Xq[:, 3] - Xq[:, 0]
        area = float(np.linalg.norm(np.cross(e1, e2), axis=1).sum())
        planes.append([n[0], n[1], n[2], area, float(np.nanmedian(zc[ok])), float(quality), scale_hint, base_rel])
        notes.append(f"{float(np.nanmedian(zc[ok])):.1f}m{scale_note}")
    if not quads:
        log(f"burst {b}: no plane survived (dropped {drops})")
        return None
    rec = dict(quads_cam=np.concatenate(quads), cols=np.concatenate(cols), pid=np.concatenate(pid),
               planes_cam=np.array(planes, np.float64), burst=np.int32(b))
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, sig=sig, **rec)
    lv = [f"{k_}:{v_[1]}" for k_, v_ in level_h.items() if isinstance(v_, tuple) and v_[1] != "DA"]
    log(f"burst {b}: {len(planes)} planes kept ({', '.join(notes)}); walls by contact/stereo/lines/depth "
        f"{quality_count['contact']}/{quality_count['stereo']}/{quality_count['lines']}/{quality_count['depth']}; dropped {drops['behind']} behind, "
        f"{drops['far']} far, {drops['small']} small; {drops.get('contact_vs_lines', 0)} contact lines overruled by the wall's own edges; "
        f"{len(rec['quads_cam']):,} tiles  [{metric_w}]")
    return to_world(rec, pose, args, depth_scale)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def subset_record(pb, keep):
    """A per-burst record restricted to the tiles flagged in keep; planes with
    no tile left disappear, the others get centre, offset and area refreshed."""
    pid = pb["pid"][keep]
    quads = pb["quads"][keep]
    old = np.unique(pid)
    planes = []
    for o in old:
        pl = pb["planes"][o].copy()
        q = quads[pid == o].astype(np.float64)
        cent = q.reshape(-1, 3).mean(0)
        e1 = q[:, 1] - q[:, 0]; e2 = q[:, 3] - q[:, 0]
        pl[3] = float(pl[:3] @ cent); pl[4:7] = cent
        pl[7] = float(np.linalg.norm(np.cross(e1, e2), axis=1).sum())
        planes.append(pl)
    out = dict(pb)
    out.update(quads=quads, cols=pb["cols"][keep], pid=np.searchsorted(old, pid).astype(np.int32),
               planes=np.array(planes, np.float64).reshape(-1, pb["planes"].shape[1]))
    return out


def closer_view_veto(per_burst, K, hw, block, args, log=print):
    """When views disagree about a wall, the view that stood closer to it wins.
    Each wall tile is projected into every keyframe whose camera was nearer to
    that tile than the keyframe that made it (by --veto-closer).  If that
    keyframe's own surface along the ray lies beyond the tile by more than
    --veto-rel of the depth plus --veto-abs, it looked straight through the
    claimed wall (saw floor or a farther wall there): the tile is contradicted.
    Surfaces in front of the tile (occlusion) and rays with no surface are no
    evidence, and neither is a surface placed with weaker evidence than the
    wall itself (a depth-only plane cannot veto a contact wall: on dark facades
    DepthAnything puts the nearer view's wall up to twice too far, and the
    contact line is exact).  A wall with at least --veto-min contradicted tiles
    loses them; if they are at least half of its witnessed tiles and
    --veto-frac of all its tiles, the whole wall goes (a plane is rigid, so a
    large contradicted patch means its depth is wrong everywhere); a smaller
    contradicted patch on a big wall is trimmed, since the far end of a long
    oblique facade can disagree through a small heading or pose error while
    the rest is right."""
    H, W = hw; hb, wb = H // block, W // block
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def project(pb, X):
        Xc = world_to_cam(X, float(pb["yaw"]), float(pb["pitch"]), pb["cam"])
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = Xc[:, 0] / z * fx + cx; v = Xc[:, 1] / z * fy + cy
        inside = (z > 0.3) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
        cu = np.clip(np.floor(np.nan_to_num(u) / block), 0, wb - 1).astype(np.int64)
        cv_ = np.clip(np.floor(np.nan_to_num(v) / block), 0, hb - 1).astype(np.int64)
        return z, cu, cv_, inside

    # each keyframe's own surface depth and placement quality per tile cell (nearest tile wins)
    depth_maps, qual_maps = [], []
    for pb in per_burst:
        z, cu, cv_, inside = project(pb, pb["quads"].astype(np.float64).mean(1))
        cells = (cv_ * wb + cu)[inside]
        grid = np.full(hb * wb, np.inf)
        np.minimum.at(grid, cells, z[inside])
        grid[~np.isfinite(grid)] = np.nan
        q_tile = pb["planes"][:, 9].astype(np.int64)[pb["pid"][inside]]
        order = np.argsort(-z[inside], kind="stable")          # farthest first, so the nearest writes last
        qgrid = np.full(hb * wb, -1, np.int64); qgrid[cells[order]] = q_tile[order]
        depth_maps.append(grid.reshape(hb, wb)); qual_maps.append(qgrid.reshape(hb, wb))

    out = []
    n_checked = n_drop = n_trim = n_trim_tiles = 0
    drop_q = {0: 0, 1: 0, 2: 0}
    for ia, pb in enumerate(per_burst):
        X = pb["quads"].astype(np.float64).mean(1)
        dist_a = np.linalg.norm(X - pb["cam"], axis=1)
        qual = pb["planes"][:, 9].astype(int)
        wall = qual[pb["pid"]] < 3
        veto = np.zeros(len(X), bool); witness = np.zeros(len(X), bool)
        for ib, pc in enumerate(per_burst):
            if ib == ia:
                continue
            dist_b = np.linalg.norm(X - pc["cam"], axis=1)
            idx = np.nonzero(wall & (dist_b < args.veto_closer * dist_a))[0]
            if len(idx) == 0:
                continue
            z, cu, cv_, inside = project(pc, X[idx])
            idx = idx[inside]; z = z[inside]
            zb = depth_maps[ib][cv_[inside], cu[inside]]
            seen = np.isfinite(zb) & (qual_maps[ib][cv_[inside], cu[inside]] >= qual[pb["pid"][idx]])
            margin = args.veto_rel * z + args.veto_abs
            through = seen & (zb > z + margin)
            agree = seen & (np.abs(zb - z) <= margin)
            veto[idx[through]] = True
            witness[idx[through | agree]] = True
        keep = np.ones(len(X), bool)
        for i in range(len(pb["planes"])):
            if qual[i] >= 3:
                continue
            sel = pb["pid"] == i
            n_checked += 1
            nv = int(veto[sel].sum()); nw = int(witness[sel].sum())
            if nv < args.veto_min:
                continue
            if nv >= 0.5 * nw and nv >= args.veto_frac * int(sel.sum()):
                keep[sel] = False; n_drop += 1; drop_q[min(qual[i], 2)] += 1
            else:
                keep[sel & veto] = False; n_trim += 1; n_trim_tiles += nv
        out.append(subset_record(pb, keep) if not keep.all() else pb)
    log(f"closer-view veto: {n_checked} walls checked; {n_drop} dropped (by depth/lines/contact "
        f"{drop_q[0]}/{drop_q[1]}/{drop_q[2]}), {n_trim} trimmed by {n_trim_tiles:,} tiles")
    return [pb for pb in out if len(pb["planes"])]


def working_intrinsics(md, b, args):
    """K and (H, W) of the working frame plane_view fits in (--res wide)."""
    f0 = next((md / "frames" / f"burst_{b:04d}").glob("*.jpg"))
    Hf, Wf = cv2.imread(str(f0)).shape[:2]
    Wk = int(args.res); Hk = int(round(Hf * args.res / Wf))
    return G.intrinsics(G.focal_from_fov(args.fov, Wk), Wk, Hk), (Hk, Wk)


def wall_basis(n):
    """Two unit vectors spanning the plane with normal n (u horizontal)."""
    u = np.cross(n, [0.0, 1.0, 0.0]); u /= max(np.linalg.norm(u), 1e-9)
    v = np.cross(n, u); v /= max(np.linalg.norm(v), 1e-9)
    return u, v


def burst_pairs_ok(per_burst, span, cam_dist):
    """Which keyframe pairs may share a surface: within `span` of each other in sequence, or
    cameras within `cam_dist` metres of each other.  A keyframe that turns on the spot, or
    comes back down the same street, sees the walls of keyframes far away in sequence; the
    old sequence-only rule left those as duplicates (34 of kr7's 44 duplicate wall pairs)."""
    b = np.array([int(pb["burst"]) for pb in per_burst]); cams = np.array([pb["cam"] for pb in per_burst], np.float64)
    ok = np.abs(b[:, None] - b[None, :]) <= span
    if cam_dist > 0 and len(cams):
        ok |= np.linalg.norm(cams[:, None, :] - cams[None, :, :], axis=-1) <= cam_dist
    np.fill_diagonal(ok, False)
    return ok


def match_walls(per_burst, span=3, deg=15.0, reach=2.5, overlap=0.2, gap=0.6, n_samp=1500, same_side=False, pair_ok=None):
    """Pairs of upright walls from different keyframes that are the same wall.

    Two walls match when they are parallel within `deg`, their footprints
    overlap or touch (looked at along either one's normal, at least `overlap` of the
    other's sample points land within `gap` of its sheet) and they stand at
    most `reach` apart along the normal where they meet; keyframes at most `span` apart in
    sequence (or any pair `pair_ok` allows, see burst_pairs_ok).  Where a wall has several candidates in one keyframe, only
    those within 0.5 m of its nearest candidate there are kept, so a bus in
    front of a facade pairs with the bus, not the facade.  With `same_side`
    the two normals must point the same way (both cameras on the same side).
    Returns (recs, pairs): recs describe each wall (k = index into per_burst,
    b = burst, i = plane index, n, d, c, area, quality, dist); pairs are
    dicts with ia, ib (indices into recs), off (metres apart) and overlap."""
    from scipy.spatial import cKDTree
    recs = []
    for k, pb in enumerate(per_burst):
        for i, pl in enumerate(pb["planes"]):
            if pl[9] >= 3 or abs(pl[1]) >= 0.5:
                continue
            q = pb["quads"][pb["pid"] == i].reshape(-1, 3).astype(np.float64)
            if len(q) == 0:
                continue
            sel = np.linspace(0, len(q) - 1, min(n_samp, len(q))).astype(int)
            u, v = wall_basis(pl[:3])
            pts = q[sel]
            recs.append(dict(k=k, b=int(pb["burst"]), i=i, n=pl[:3].astype(np.float64).copy(), d=float(pl[3]),
                             c=pl[4:7].astype(np.float64).copy(), area=float(pl[7]), quality=int(pl[9]),
                             dist=float(np.linalg.norm(pl[4:7] - pb["cam"])), pts=pts, u=u, v=v,
                             tree=cKDTree(np.stack([pts @ u, pts @ v], 1))))
    cos_t = math.cos(math.radians(deg))
    cand = []
    for ia, a in enumerate(recs):
        for ib in range(ia + 1, len(recs)):
            c = recs[ib]
            if a["b"] == c["b"] or (not pair_ok[a["k"], c["k"]] if pair_ok is not None else abs(a["b"] - c["b"]) > span):
                continue
            dot = float(a["n"] @ c["n"])
            if (dot if same_side else abs(dot)) < cos_t:
                continue
            off = max(abs(float(a["n"] @ c["c"]) - a["d"]), abs(float(c["n"] @ a["c"]) - c["d"]))
            if off > max(reach, 3.0):
                continue
            da, _ = a["tree"].query(np.stack([c["pts"] @ a["u"], c["pts"] @ a["v"]], 1), k=1, distance_upper_bound=gap)
            dc, _ = c["tree"].query(np.stack([a["pts"] @ c["u"], a["pts"] @ c["v"]], 1), k=1, distance_upper_bound=gap)
            ov = max(float(np.isfinite(da).mean()), float(np.isfinite(dc).mean()))
            if ov < overlap:
                continue
            # the disagreement where the two meet: each wall's sample points that lie within `gap` of the other's
            # footprint, against the other's plane.  Measured at the centres instead, two adjacent pieces of one
            # wall read a few degrees of normal error times the distance between them and never stitch.
            seam = []
            near_c = c["pts"][np.isfinite(da)]; near_a = a["pts"][np.isfinite(dc)]
            if len(near_c) >= 10:
                seam.append(float(np.median(np.abs(near_c @ a["n"] - a["d"]))))
            if len(near_a) >= 10:
                seam.append(float(np.median(np.abs(near_a @ c["n"] - c["d"]))))
            if seam:
                off = max(seam)
            if off > reach:
                continue
            cand.append(dict(ia=ia, ib=ib, off=off, overlap=ov))
    # per wall and other keyframe, keep only candidates close to the nearest one
    best = {}
    for pr in cand:
        for me, other in ((pr["ia"], pr["ib"]), (pr["ib"], pr["ia"])):
            key = (me, recs[other]["b"])
            best[key] = min(best.get(key, np.inf), pr["off"])
    pairs = [pr for pr in cand
             if pr["off"] <= best[(pr["ia"], recs[pr["ib"]]["b"])] + 0.5 and pr["off"] <= best[(pr["ib"], recs[pr["ia"]]["b"])] + 0.5]
    return recs, pairs


def find_floaters(per_burst, K, hw, block, args, log=print):
    """Depth-placed sheets hanging in the air (no other keyframe's geometry
    touches their edge) that are a mirage of something farther back (or, for level sheets, the floor they float above or sink
    below).  The sheet lands on the first surface behind it along its camera's
    rays that carries the sheet's colours at the hits, and nothing solid
    (exact geometry, or a depth sheet that other keyframes' geometry touches)
    that looks like the sheet's own pixels may stand between them along the
    rays (a plane of another colour in the way is misplaced geometry: the
    camera did not see it there).  Returns dicts (kp, ip, bp: the
    floater; kq, iq, bq: the plane it belongs to; scale, air, support,
    resid, corr, tiles, target)."""
    from scipy.spatial import cKDTree
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = []
    floor_pts, floor_cols, floor_of = [], [], {}
    for k, pb in enumerate(per_burst):
        cents = pb["quads"].astype(np.float64).mean(1)
        for i, pl in enumerate(pb["planes"]):
            sel = pb["pid"] == i
            c = cents[sel]
            if len(c) == 0:
                continue
            n = pl[:3] / max(np.linalg.norm(pl[:3]), 1e-9)
            P.append(dict(k=k, i=i, b=int(pb["burst"]), cent=c, cols=pb["cols"][sel].astype(np.float64), n=n,
                          d=float(n @ pl[4:7]), quality=int(pl[9]), tree=cKDTree(c), lo=c.min(0), hi=c.max(0),
                          spacing=float(np.median(np.linalg.norm(c - np.asarray(pb["cam"]), axis=1))) * block / fx))
            if int(pl[9]) >= 3:
                floor_pts.append(c); floor_cols.append(P[-1]["cols"]); floor_of.setdefault(k, (k, i, int(pb["burst"])))
    floor = None
    if floor_pts:
        fp = np.concatenate(floor_pts)
        floor = dict(pts=fp, cols=np.concatenate(floor_cols), tree=cKDTree(fp), spacing=0.15)
    cos_t = math.cos(math.radians(args.float_deg))
    r = args.float_touch
    out = []
    n_iso = 0; n_blocked = 0

    def target_colour(q, hits, spacing_p):
        """mean colour of q's tiles around each hit, over a radius set by the coarser of
        the two tilings (a far sheet's tile covers several of a near view's tiles, and a
        near sheet's hit falls between a far view's tiles; one nearest tile is noise)"""
        radius = min(0.6, 2.5 * max(spacing_p, q["spacing"]) + 0.05)
        dd, jj = q["tree"].query(hits, k=12, distance_upper_bound=radius)
        okm = np.isfinite(dd)
        jj = np.where(okm, jj, 0)
        col = q["cols"][jj] * okm[..., None]
        return col.sum(1) / np.maximum(okm.sum(1), 1)[:, None]

    def colour_ok(cp, cq):
        off = np.median(cp - cq, axis=0)
        resid = float(np.mean(np.median(np.abs(cp - cq - off), axis=0)))
        gp = cp.mean(1); gq = cq.mean(1)
        corr = float(np.corrcoef(gp, gq)[0, 1]) if gp.std() > 6 and gq.std() > 6 else np.nan
        ok = resid <= args.float_colour and float(np.abs(off).max()) <= 60.0 and not (np.isfinite(corr) and corr < 0.0)
        return ok, resid, corr

    # how much of each depth sheet's edge is air; only other keyframes' geometry
    # counts as attachment, because a mirage's own-frame neighbours are mirages
    # at the same wrong depth and touch it.  Exact planes and attached sheets
    # are solid; airborne sheets are not (they may be mirages themselves).
    for p in P:
        p["air"] = 0.0; p["solid"] = True
        if p["quality"] > 1 or len(p["cent"]) < args.float_min_tiles:
            continue
        pb = per_burst[p["k"]]; cam = np.asarray(pb["cam"], np.float64)
        Xc = world_to_cam(p["cent"], float(pb["yaw"]), float(pb["pitch"]), cam)
        z = np.maximum(Xc[:, 2], 1e-6)
        cu = np.floor((Xc[:, 0] / z * fx + cx) / block).astype(np.int64)
        cv_ = np.floor((Xc[:, 1] / z * fy + cy) / block).astype(np.int64)
        cells = set(zip(cu.tolist(), cv_.tolist()))
        edge = np.array([any((a + dx, b_ + dy) not in cells for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                         for a, b_ in zip(cu.tolist(), cv_.tolist())], bool)
        if edge.sum() < 4:
            continue
        bpts = p["cent"][edge]
        attached = np.zeros(len(bpts), bool)
        for q in P:
            # only exact geometry of other keyframes grounds a sheet: depth sheets of
            # neighbouring keyframes share DepthAnything's errors and prop each other up
            if q["k"] == p["k"] or q["quality"] < 2 or np.any(q["hi"] < p["lo"] - r) or np.any(q["lo"] > p["hi"] + r):
                continue
            dd, _ = q["tree"].query(bpts, k=1, distance_upper_bound=r)
            attached |= np.isfinite(dd)
            if attached.mean() > 1.0 - args.float_air:
                break
        p["air"] = 1.0 - float(attached.mean())
        p["solid"] = p["air"] < args.float_air
    for p in P:
        if p["quality"] > 1 or p["solid"]:
            continue
        air = p["air"]
        pb = per_burst[p["k"]]; cam = np.asarray(pb["cam"], np.float64)
        n_iso += 1
        rays = p["cent"] - cam; t_p = np.linalg.norm(rays, axis=1); dirs = rays / t_p[:, None]
        best = None
        near_miss = None          # (stage, text) of the closest failed candidate, for --float-verbose
        # the floor as the object a level sheet floats above or sinks below
        if floor is not None and abs(p["n"][1]) > 0.7 and p["k"] in floor_of:
            with np.errstate(divide="ignore", invalid="ignore"):
                t_f = -cam[1] / dirs[:, 1]
            ratio = t_f / t_p
            use = np.isfinite(ratio) & (ratio > 0.3) & (ratio < args.float_max_back) & (np.abs(ratio - 1.0) > 0.1)
            if use.mean() >= 0.5:
                hits = cam + dirs[use] * t_f[use][:, None]
                dd, jj = floor["tree"].query(hits, k=1, distance_upper_bound=args.float_gap)
                on = np.isfinite(dd)
                support = float(on.sum()) / len(p["cent"])
                if support >= args.float_support:
                    ok, resid, corr = colour_ok(p["cols"][use][on], target_colour(floor, hits[on], p["spacing"]))
                    if ok:
                        kq, iq, bq = floor_of[p["k"]]
                        best = dict(score=support + 0.3 - resid / 100.0, kq=kq, iq=iq, bq=bq, qq=3, support=support, resid=resid,
                                    corr=corr, scale=float(np.median(ratio[use][on])), target="floor")
        floor_best = best; best = None
        if floor_best is not None:
            floor_best["mode"] = "project"; floor_best["k"] = floor_best["scale"]
        Xc_p = world_to_cam(p["cent"], float(pb["yaw"]), float(pb["pitch"]), cam)
        v_p = Xc_p[:, 1] / np.maximum(Xc_p[:, 2], 1e-6) * fy + cy
        bottom = v_p >= np.percentile(v_p, 85)                 # the sheet's lowest tiles in the image
        cands = []
        for q in P:
            if q is p or q["k"] == p["k"] or q["quality"] >= 3 or abs(float(p["n"] @ q["n"])) < cos_t:
                continue
            den = dirs @ q["n"]
            with np.errstate(divide="ignore", invalid="ignore"):
                t_q = (q["d"] - float(q["n"] @ cam)) / den
            ratio = t_q / t_p
            # the surface may be behind the sheet (drawn too near) or, if it is solid, in
            # front of it (drawn too far: the camera saw that surface, not the sheet's depth)
            sides = [("behind", np.isfinite(ratio) & (ratio > 1.0 + args.float_min_back) & (ratio < args.float_max_back) & (t_q - t_p < 30.0))]
            if q["solid"] and q["quality"] >= 2:
                sides.append(("front", np.isfinite(ratio) & (ratio < 1.0 / (1.0 + args.float_min_back)) & (ratio > max(1.0 / args.float_max_back, 0.3))))
            for side, behind in sides:
                if behind.mean() < 0.5:
                    continue
                hits = cam + dirs[behind] * t_q[behind][:, None]
                dd, jj = q["tree"].query(hits, k=1, distance_upper_bound=args.float_gap if side == "behind" else 2.0 * args.float_gap)
                on = np.isfinite(dd)
                support = float(on.sum()) / len(p["cent"])
                if support < args.float_support:
                    if support >= 0.2 and (near_miss is None or near_miss[0] < 1 or (near_miss[0] == 1 and support > near_miss[2])):
                        near_miss = (1, f"kf{q['b']} plane {q['i']} q{q['quality']} x{float(np.median(ratio[behind])):.1f}: support only {support:.2f}", support)
                    continue
                ok, resid, corr = colour_ok(p["cols"][behind][on], target_colour(q, hits[on], p["spacing"]))
                # a surface in front overrules the sheet's own depth only on textured
                # agreement: both cameras must have seen the same picture there (a plain
                # colour match pulled dark sheets onto any dark exact plane in front)
                if side == "front" and not (np.isfinite(corr) and corr >= 0.3):
                    ok = False
                if not ok:
                    if near_miss is None or near_miss[0] < 2 or (near_miss[0] == 2 and support > near_miss[2]):
                        near_miss = (2, f"kf{q['b']} plane {q['i']} q{q['quality']} x{float(np.median(ratio[behind][on])):.1f}: support {support:.2f} but colour resid {resid:.0f} corr {corr:.2f}", support)
                    continue
                sel_b = bottom[behind][on]
                k_bottom = float(np.median(ratio[behind][on][sel_b])) if sel_b.sum() >= 4 else float(np.median(ratio[behind][on]))
                cands.append(dict(q=q, side=side, support=support, resid=resid, corr=corr, scale=float(np.median(ratio[behind][on])),
                                  k_bottom=k_bottom, idx=np.nonzero(behind)[0][on], hits=hits[on], t_q=t_q,
                                  angle=math.degrees(math.acos(min(1.0, abs(float(p["n"] @ q["n"])))))))
        # the mirage lands on the FIRST surface along the camera's rays that looks like
        # it (whatever its orientation: a staircase is a slope to DepthAnything and a
        # wall to the contact line); an exact surface within 20% of that distance is
        # preferred to a depth one
        if cands:
            r0 = min(c["scale"] for c in cands)
            cands.sort(key=lambda c: (c["scale"] > 1.2 * r0, -(c["q"]["quality"] >= 2), c["scale"]))
        for c in cands:
            q, idx, t_q = c["q"], c["idx"], c["t_q"]
            # nothing solid that looks like the sheet may stand between them along the rays
            seg_lo = np.minimum(p["cent"][idx], c["hits"]).min(0) - args.float_gap
            seg_hi = np.maximum(p["cent"][idx], c["hits"]).max(0) + args.float_gap
            blocked = np.zeros(len(idx), bool)
            for rr in P:
                if c["side"] == "front" or rr is p or rr is q or not rr["solid"] or np.any(rr["hi"] < seg_lo) or np.any(rr["lo"] > seg_hi):
                    continue
                den_r = dirs[idx] @ rr["n"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_r = (rr["d"] - float(rr["n"] @ cam)) / den_r
                mid = np.isfinite(t_r) & (t_r > 1.1 * t_p[idx]) & (t_r < 0.9 * t_q[idx])
                if not mid.any():
                    continue
                ddr, jr = rr["tree"].query(cam + dirs[idx][mid] * t_r[mid][:, None], k=1, distance_upper_bound=args.float_gap)
                hit_r = np.isfinite(ddr)
                if hit_r.sum() >= 5:
                    # an occluder must look like what this camera saw along the rays:
                    # the sheet's own pixels.  A plane of another colour standing in
                    # the way is misplaced geometry, not something the view looked at.
                    ok_r, _, _ = colour_ok(p["cols"][idx][mid][hit_r], rr["cols"][jr[hit_r]])
                    if not ok_r:
                        continue
                blocked[np.nonzero(mid)[0][hit_r]] = True
                if blocked.mean() > args.float_block:
                    break
            if blocked.mean() > args.float_block:
                n_blocked += 1
                near_miss = (3, f"kf{q['b']} plane {q['i']} q{q['quality']} x{c['scale']:.1f}: refused, {blocked.mean() * 100:.0f}% of the rays cross a solid plane of the same look first", c["support"])
                if getattr(args, "float_verbose", False):
                    log(f"   kf{p['b']} plane {p['i']} ({len(p['cent'])} tiles): kf{q['b']} plane {q['i']} q{q['quality']} x{c['scale']:.1f} back "
                        f"support {c['support']:.2f} resid {c['resid']:.0f} REFUSED, {blocked.mean() * 100:.0f}% of the rays cross another plane first")
                continue
            # walls are re-projected onto the surface (DepthAnything's normals are too
            # rough to keep).  A level-ish sheet against an upright surface (a staircase
            # against its contact wall) keeps its shape and is pushed along the rays until
            # its bottom edge reaches the surface's contact line, or by its median ratio
            # for a depth-placed one
            if abs(p["n"][1]) > 0.5 and abs(q["n"][1]) < 0.5:
                mode, k = "push", (c["k_bottom"] if q["quality"] >= 2 else c["scale"])
                if k > 1.0:
                    # pushed back until it touches a wall: the first exact surface any of
                    # its tiles reaches (its own keyframe's walls included; their footprint
                    # is extended 1.5 m, the wall continues behind what hid its base)
                    for S in P:
                        if S is p or S is q or S["quality"] < 2 or abs(S["n"][1]) > 0.5:
                            continue
                        den_s = dirs @ S["n"]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            r_s = (S["d"] - float(S["n"] @ cam)) / den_s / t_p
                        okr = np.isfinite(r_s) & (r_s > 1.05) & (r_s < k)
                        if okr.sum() < 5:
                            continue
                        dds, _ = S["tree"].query(cam + dirs[okr] * (r_s[okr] * t_p[okr])[:, None], k=1, distance_upper_bound=1.5)
                        if np.isfinite(dds).sum() >= 5:
                            k_stop = float(np.percentile(r_s[okr][np.isfinite(dds)], 5))
                            if k_stop < k:
                                k = k_stop; c["stop"] = f"kf{S['b']} plane {S['i']}"
            else:
                mode, k = "project", c["scale"]
            best = dict(score=0.0, kq=q["k"], iq=q["i"], bq=q["b"], qq=q["quality"], support=c["support"], resid=c["resid"],
                        corr=c["corr"], scale=c["scale"], target="wall " + c["side"], mode=mode, k=k, stop=c.get("stop"))
            break
        # floor or wall: the nearer one, the exact floor preferred within 20%
        if floor_best is not None and (best is None or floor_best["scale"] <= 1.2 * best["scale"]):
            best = floor_best
        if best is None and getattr(args, "float_verbose", False):
            log(f"   kf{p['b']} plane {p['i']} ({len(p['cent'])} tiles, {float(np.median(t_p)):.1f} m): no match"
                + (f"; nearest miss {near_miss[1]}" if near_miss else " (nothing behind it carries its colours)"))
        if best is not None:
            out.append(dict(kp=p["k"], ip=p["i"], bp=p["b"], air=air, tiles=len(p["cent"]), quality=p["quality"], **best))
            if getattr(args, "float_verbose", False):
                log(f"   kf{p['b']} plane {p['i']} ({len(p['cent'])} tiles, {float(np.median(t_p)):.1f} m): {best['target']} kf{best['bq']} plane {best['iq']} q{best['qq']} "
                    f"x{best['scale']:.1f}, support {best['support']:.2f}, colour resid {best['resid']:.0f}, corr {best['corr']:.2f}"
                    + (f", pushed x{best['k']:.2f} as a slope" + (f" until it touches {best['stop']}" if best.get("stop") else "") if best["mode"] == "push" else ""))
    if out:
        nf = sum(f["target"] == "floor" for f in out); nfr = sum(f["target"] == "wall front" for f in out)
        npush = sum(f["mode"] == "push" for f in out)
        log(f"floaters: {n_iso} depth-placed sheets hang in the air; {len(out)} are a mirage of something else "
            f"({len(out) - nf - nfr} of a wall behind, {nfr} of a wall in front (drawn too far), {nf} of the floor; "
            f"{npush} oblique ones pushed along their rays instead of flattened); {n_blocked} wall matches refused because something stood between")
    else:
        log(f"floaters: {n_iso} depth-placed sheets hang in the air; none matched anything ({n_blocked} refused for a blocked line of sight)")
    return out


def merge_across(per_burst, args, log=print, floaters=()):
    """Union-find over planes of neighbouring bursts that are the same surface.
    Upright walls pair through match_walls; the floor and level planes through
    close agreement (same normal, centres on each other's plane, sheets
    touching).  Each surface takes the plane of its best-placed member
    (quality first, nearer camera second); the other members' tiles are
    re-projected onto it along their own cameras' lines of sight."""
    from scipy.spatial import cKDTree
    recs = []       # (burst, local index, n, d, cent, area, quads)
    for k, pb in enumerate(per_burst):
        b = int(pb["burst"])
        for i, pl in enumerate(pb["planes"]):
            q = pb["quads"][pb["pid"] == i]
            recs.append(dict(k=k, b=b, i=i, n=pl[:3], d=pl[3], c=pl[4:7], area=pl[7], q=q,
                             quality=int(pl[9]) if len(pl) > 9 else 0, level_y=float(pl[12]) if len(pl) > 12 else np.nan,
                             dist=float(np.linalg.norm(pl[4:7] - pb["cam"])),
                             upright=bool(pl[9] < 3 and abs(pl[1]) < 0.5)))
    index = {(r["b"], r["i"]): m for m, r in enumerate(recs)}
    is_float = {}
    for f in floaters:
        if (f["bp"], f["ip"]) in index and (f["bq"], f["iq"]) in index:
            is_float[index[(f["bp"], f["ip"])]] = (f.get("mode", "project"), float(f.get("k", 1.0)))
    trees = []
    for r in recs:
        pts = r["q"].reshape(-1, 3)
        sel = np.linspace(0, len(pts) - 1, min(1500, len(pts))).astype(int)
        trees.append((pts[sel], cKDTree(pts[sel])))
    uf = UF(len(recs))
    cos_t = math.cos(math.radians(args.merge_deg))
    pair_ok = burst_pairs_ok(per_burst, args.merge_span, args.merge_cam)
    n_pairs = 0; n_absorbed = 0
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, c = recs[i], recs[j]
            if a["upright"] and c["upright"]:
                continue                                    # walls pair below
            if a["k"] == c["k"] or not pair_ok[a["k"], c["k"]]:
                continue
            dot = abs(float(a["n"] @ c["n"]))
            absorb = False
            if dot < cos_t:
                # a depth-placed sheet lying on an exactly placed level surface, tilted the way
                # DepthAnything tilts a textureless floor (kr7: 43 of 45 floor fragments failed
                # only the angle test): it is that surface, and gets flattened onto it
                e, s_ = (a, c) if a["quality"] >= 2 else (c, a)
                if (e["quality"] >= 2 and s_["quality"] == 0 and not e["upright"] and not s_["upright"] and dot >= 0.5
                        and abs(float(e["n"] @ s_["c"]) - e["d"]) <= args.merge_dist):
                    ps = trees[i if s_ is a else j][0]
                    absorb = bool(np.mean(np.abs(ps @ e["n"] - e["d"]) <= 0.5) >= 0.7)
                if not absorb:
                    continue
            both_exact = a["quality"] >= 2 and c["quality"] >= 2
            if not absorb:
                md_ = (min(args.merge_dist, args.level_tol) if both_exact else 3 * args.merge_dist)
                if abs(float(a["n"] @ c["c"]) - a["d"]) > md_ or abs(float(c["n"] @ a["c"]) - c["d"]) > md_:
                    continue
                if both_exact and np.isfinite(a["level_y"]) and np.isfinite(c["level_y"]) and abs(a["level_y"] - c["level_y"]) > args.level_tol:
                    continue
            pa, ta = trees[i]; pc, tc = trees[j]
            dd, _ = tc.query(pa, k=1, distance_upper_bound=args.merge_gap)
            if not np.isfinite(dd).any():
                continue
            uf.union(i, j); n_pairs += 1; n_absorbed += absorb
    wrecs, pairs = match_walls(per_burst, span=args.merge_span, deg=args.merge_deg, reach=args.merge_reach,
                               overlap=args.merge_overlap, gap=args.merge_gap, pair_ok=pair_ok)
    offs = np.array([pr["off"] for pr in pairs]) if pairs else np.zeros(0)
    for pr in pairs:
        wa, wc = wrecs[pr["ia"]], wrecs[pr["ib"]]
        uf.union(index[(wa["b"], wa["i"])], index[(wc["b"], wc["i"])])
    for f in floaters:
        if (f["bp"], f["ip"]) in index and (f["bq"], f["iq"]) in index:
            uf.union(index[(f["bp"], f["ip"])], index[(f["bq"], f["iq"])])
    groups = {}
    for k in range(len(recs)):
        groups.setdefault(uf.find(k), []).append(k)
    lv_ = np.array([r["level_y"] for r in recs if not r["upright"] and np.isfinite(r["level_y"])])
    log(f"levels: {len(lv_)} level planes with a measured height, {np.min(lv_) if len(lv_) else 0:+.2f}..{np.max(lv_) if len(lv_) else 0:+.2f} m")
    log(f"merge: {len(recs)} planes from {len(per_burst)} bursts; {len(pairs)} wall pairs (offsets median "
        f"{np.median(offs) if len(offs) else 0:.2f} m, {int((offs > 0.9).sum())} beyond the old 0.9 m band) and "
        f"{n_pairs} floor/level pairs ({n_absorbed} depth sheets absorbed by the level they lie on) -> {len(groups)} surfaces")
    # each surface: the best member's plane, the others re-projected onto it along their lines of sight
    quads, cols, gid, bursts = [], [], [], []
    surf = []
    n_raster = 0; n_moved = 0
    for g, (rep, members) in enumerate(groups.items()):
        best = max(members, key=lambda k: (k not in is_float, recs[k]["quality"], -recs[k]["dist"]))
        n = recs[best]["n"] / max(np.linalg.norm(recs[best]["n"]), 1e-9); d = float(recs[best]["d"])
        wsum = sum(recs[k]["area"] for k in members)
        member_q, member_c, member_b, member_p = [], [], [], []
        pushed_q, pushed_c, pushed_b = [], [], []          # oblique floaters keep their shape: not flattened
        for k in members:
            r = recs[k]; pb = per_burst[r["k"]]
            q = r["q"].astype(np.float64)
            c = pb["cols"][pb["pid"] == r["i"]]
            # the best member paints first, then other exact views, then depth views, floaters last
            pr = 0 if k == best else (3 if k in is_float else (1 if r["quality"] >= 2 else 2))
            if k != best:
                cam = pb["cam"]
                rays = q - cam
                if is_float.get(k, ("project", 1.0))[0] == "push":
                    qp = cam + rays * is_float[k][1]
                    okp = np.all(np.linalg.norm(qp - cam, axis=-1) < 1.15 * args.d_max, axis=1)
                    if okp.any():
                        pushed_q.append(qp[okp]); pushed_c.append(c[okp])
                        pushed_b.append(np.full(int(okp.sum()), r["b"], np.int32)); n_moved += int(okp.sum())
                    continue
                den = rays @ n
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (d - float(n @ cam)) / den
                if k in is_float:
                    # a mirage pulled back to the surface behind it: along the rays, up to float_max_back
                    # times its distance - but never beyond the reach any plane is given (1.15 d_max from
                    # its camera: kr7's spawn had a 9 m depth sheet pushed into a 28 m tall, 35 m wide one)
                    ok = np.all(np.isfinite(t) & (t > 0.1) & (t < args.float_max_back + 1.0)
                                & (np.linalg.norm(rays * np.nan_to_num(t)[..., None], axis=-1) < 1.15 * args.d_max), axis=1)
                    if not ok.any():
                        continue
                    q = cam + rays[ok] * t[ok][..., None]; c = c[ok]
                else:
                    # an ordinary member already sits near the surface: along its line of sight only
                    # while that changes its distance by at most merge_pull (a grazing ray smears a
                    # 1 m offset into a 10 m streak - kr7's 101 m "wall"), otherwise straight onto
                    # the plane; a tile that would move more than merge_reach stays out
                    along = np.all(np.isfinite(t) & (t > 1.0 / args.merge_pull) & (t < args.merge_pull), axis=1)
                    q_al = cam + rays * np.where(along[:, None], t, 1.0)[..., None]
                    q_or = q - ((q @ n) - d)[..., None] * n
                    q_new = np.where(along[:, None, None], q_al, q_or)
                    ok = np.linalg.norm(q_new - q, axis=-1).max(axis=1) <= args.merge_reach
                    if not ok.any():
                        continue
                    q = q_new[ok]; c = c[ok]
                n_moved += int(ok.sum())
            member_q.append(q); member_c.append(c)
            member_b.append(np.full(len(q), r["b"], np.int32)); member_p.append(np.full(len(q), pr, np.int64))
        if not member_q and not pushed_q:
            continue
        if len(member_q) >= 2 and args.cell > 0:
            q, c, bb = rasterise(np.concatenate(member_q), np.concatenate(member_c), np.concatenate(member_b), n, d, args.cell,
                                 prio=np.concatenate(member_p))
            n_raster += 1
        elif member_q:
            q, c, bb = np.concatenate(member_q), np.concatenate(member_c), np.concatenate(member_b)
        else:
            q, c, bb = np.zeros((0, 4, 3)), np.zeros((0, 3), np.uint8), np.zeros(0, np.int32)
        if pushed_q:
            q = np.concatenate([q] + pushed_q); c = np.concatenate([c] + pushed_c); bb = np.concatenate([bb] + pushed_b)
        quads.append(q.astype(np.float32)); cols.append(c.astype(np.uint8))
        gid.append(np.full(len(q), len(surf), np.int32)); bursts.append(bb.astype(np.int32))
        surf.append([n[0], n[1], n[2], d, wsum, len(members), recs[best]["level_y"], float(recs[best]["quality"])])
    if n_raster:
        log(f"rasterised {n_raster} merged surfaces into single layers ({args.cell * 100:.0f} cm cells); "
            f"{n_moved:,} tiles re-projected onto their surface's best placement")
    return (np.concatenate(quads), np.concatenate(cols), np.concatenate(gid), np.concatenate(bursts),
            np.array(surf, np.float64))


def rasterise(q, c, b, n, d, cell, prio=None):
    """Splat flattened quads (N,4,3) onto a 2-D grid in the plane n·X = d and
    re-emit one quad per occupied cell.  A cell takes the colour of its best
    member (lowest prio; the mean where several tie), so a sharper, better
    placed view is not blended with a coarser copy that landed a little off."""
    if prio is None:
        prio = np.zeros(len(q), np.int64)
    o = q.reshape(-1, 3).mean(0); o = o - (o @ n - d) * n
    a = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    rel = q - o
    u = rel @ e1; v = rel @ e2                              # (N,4)
    cu = np.floor(u.mean(1) / cell).astype(np.int64); cv_ = np.floor(v.mean(1) / cell).astype(np.int64)
    # a tile bigger than a cell covers its whole bbox
    u0, u1 = np.floor(u.min(1) / cell).astype(np.int64), np.floor(u.max(1) / cell).astype(np.int64)
    v0, v1 = np.floor(v.min(1) / cell).astype(np.int64), np.floor(v.max(1) / cell).astype(np.int64)
    big = ((u1 - u0 + 1) * (v1 - v0 + 1)) > 1
    keys = {}
    def put(k, col, bi, pr):
        cur = keys.get(k)
        if cur is None or pr < cur[3]:
            keys[k] = (col.copy(), 1, bi, pr)
        elif pr == cur[3]:
            keys[k] = (cur[0] + col, cur[1] + 1, cur[2], pr)
    cf = c.astype(np.float64)
    for i in np.flatnonzero(~big):
        put((int(cu[i]), int(cv_[i])), cf[i], int(b[i]), int(prio[i]))
    for i in np.flatnonzero(big):
        span = (u1[i] - u0[i] + 1) * (v1[i] - v0[i] + 1)
        if span > 400:
            put((int(cu[i]), int(cv_[i])), cf[i], int(b[i]), int(prio[i])); continue
        for uu in range(u0[i], u1[i] + 1):
            for vv in range(v0[i], v1[i] + 1):
                put((uu, vv), cf[i], int(b[i]), int(prio[i]))
    out_q = np.empty((len(keys), 4, 3)); out_c = np.empty((len(keys), 3)); out_b = np.empty(len(keys), np.int32)
    for j, ((uu, vv), (s_, cnt, b0, _pr)) in enumerate(keys.items()):
        corners = [(uu * cell, vv * cell), ((uu + 1) * cell, vv * cell), ((uu + 1) * cell, (vv + 1) * cell), (uu * cell, (vv + 1) * cell)]
        out_q[j] = [o + cu_ * e1 + cv2_ * e2 for cu_, cv2_ in corners]
        out_c[j] = s_ / cnt; out_b[j] = b0
    return out_q, out_c, out_b


def write_ply(path, quads, cols):
    n = len(quads)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment overslam y_up rgb\n")
        f.write(f"element vertex {4 * n}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {2 * n}\nproperty list uchar int vertex_indices\nend_header\n")
        for q, c in zip(quads, cols):
            for v in q:
                f.write(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f} {c[0]} {c[1]} {c[2]}\n")
        for i in range(n):
            k = 4 * i
            f.write(f"3 {k} {k + 1} {k + 2}\n3 {k} {k + 2} {k + 3}\n")


def topdown(path, quads, gid, cams, map_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#181820"); ax.set_facecolor("#181820")
    polys = quads[:, :, [0, 2]]
    fc = PALETTE[gid % len(PALETTE)] / 255.0
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors="none", alpha=0.6))
    ax.plot(cams[:, 0], cams[:, 2], "-o", color="#ffffff", ms=4, lw=1.5)
    for i, c in enumerate(cams):
        ax.text(c[0] + 0.2, c[2], str(i), color="#e6e6ea", fontsize=8)
    ax.autoscale(); ax.set_aspect("equal"); ax.tick_params(colors="#9a9aa6")
    ax.set_xlabel("x east (m)", color="#9a9aa6"); ax.set_ylabel("z north (m)", color="#9a9aa6")
    ax.set_title(f"{map_name}: plane sheets from above, one colour per merged surface; white = walked path",
                 color="#e6e6ea", fontsize=10)
    plt.savefig(path, dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)


def build_parser():
    """The command line; other scripts (fit_walk, live_map) take their defaults from it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--bursts", default=None, help="comma list of bursts to use (default: all with frames)")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: the map's calibrated value, else %.2f m)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--tol", type=float, default=0.04, help="plane fit tolerance (fraction of depth)")
    ap.add_argument("--fuse", type=float, default=0.08, help="in-view fusion tolerance (fraction of depth)")
    ap.add_argument("--fuse-share", type=float, default=0.85)
    ap.add_argument("--work", type=int, default=640); ap.add_argument("--res", type=int, default=1280)
    ap.add_argument("--max-planes", type=int, default=40)
    ap.add_argument("--block", type=int, default=8, help="tile size in half-res pixels")
    ap.add_argument("--min-px", type=int, default=600, help="smallest plane region kept (half-res pixels)")
    ap.add_argument("--d-max", type=float, default=15.0, help="drop planes whose median depth is beyond this (m); tiles further than this from the camera are cut")
    ap.add_argument("--flow-scale", action="store_true", help="also correct depth-placed planes from the flow depth (noisy; off by default)")
    ap.add_argument("--wall-slope", type=float, default=0.88,
                    help="walls' inverse-depth slope relative to the floor line, used when a burst has no contact wall")
    ap.add_argument("--no-contact", action="store_true", help="do not place walls from their floor contact line")
    ap.add_argument("--no-lines", action="store_true", help="do not take wall headings from vanishing points")
    ap.add_argument("--no-stereo", action="store_true", help="ignore stereo_points.py's triangulated points")
    ap.add_argument("--no-dense", action="store_true", help="ignore dense_stereo.py's depth (frames/burst_NNNN/stereo_dense.npz)")
    ap.add_argument("--stereo-min", type=int, default=8, help="triangulated points a region needs before they place it")
    ap.add_argument("--stereo-spread", type=float, default=0.12, help="median spread of the points about the plane, as a fraction of its distance")
    ap.add_argument("--stereo-strong", type=int, default=20, help="with at least this many well-fitting triangulated points a wall is placed by them even when it has a floor contact; the contact then measures the height of the floor it stands on")
    ap.add_argument("--contact-max", type=float, default=10.0, help="a floor contact farther than this (m) does not place a wall")
    ap.add_argument("--contact-min-pts", type=int, default=40, help="contact pixels (working resolution) a wall needs before its contact line counts")
    ap.add_argument("--level-tol", type=float, default=0.15, help="two exactly placed level surfaces merge only when their heights agree within this (m): storeys stay apart")
    ap.add_argument("--contact-vp-deg", type=float, default=30.0, help="a contact line whose heading disagrees with the wall's own vanishing point by more than this is dropped (the region is two walls fused)")
    ap.add_argument("--tracker-y", action="store_true", help="use the recorded camera heights instead of a flat floor")
    ap.add_argument("--merge-span", type=int, default=3, help="merge planes only between bursts this close in sequence ...")
    ap.add_argument("--merge-cam", type=float, default=8.0, help="... or whose cameras are within this (m) of each other, however far apart in sequence (0: sequence only)")
    ap.add_argument("--merge-pull", type=float, default=1.3, help="a merged member's tiles slide along their line of sight onto the surface when that changes their distance by at most this factor; otherwise they drop straight onto it")
    ap.add_argument("--merge-deg", type=float, default=15.0)
    ap.add_argument("--merge-dist", type=float, default=0.3, help="each centre within this of the other's plane (m)")
    ap.add_argument("--merge-gap", type=float, default=0.6, help="floor/level sheets must come within this of each other (m); also the in-plane distance that counts as footprint overlap for walls")
    ap.add_argument("--merge-reach", type=float, default=2.5, help="two overlapping parallel walls at most this far apart along the normal are the same wall (m)")
    ap.add_argument("--merge-overlap", type=float, default=0.2, help="fraction of one wall's points that must land on the other's footprint")
    ap.add_argument("--no-veto", action="store_true", help="skip the closer-view veto of walls other keyframes looked through")
    ap.add_argument("--veto-closer", type=float, default=0.8, help="a keyframe may veto a tile when its camera was this fraction of the maker's distance from it, or nearer")
    ap.add_argument("--veto-rel", type=float, default=0.2, help="see-through margin as a fraction of the tile's depth in the vetoing view")
    ap.add_argument("--veto-abs", type=float, default=0.5, help="see-through margin added in metres")
    ap.add_argument("--veto-min", type=int, default=6, help="contradicted tiles needed before a wall loses anything")
    ap.add_argument("--veto-frac", type=float, default=0.25, help="a wall is dropped whole when this fraction of all its tiles (and half of the witnessed ones) is contradicted; otherwise only those tiles go")
    ap.add_argument("--no-floaters", action="store_true", help="skip the floater pass (airborne depth sheets that are a mirage of something behind)")
    ap.add_argument("--float-air", type=float, default=0.9, help="fraction of a sheet's edge tiles with no other plane within --float-touch for it to count as airborne")
    ap.add_argument("--float-touch", type=float, default=0.4, help="metres")
    ap.add_argument("--float-deg", type=float, default=90.0, help="the plane behind must be parallel within this (default: any orientation; a staircase is a slope to DepthAnything and a wall to the contact line)")
    ap.add_argument("--float-min-back", type=float, default=0.15, help="the plane behind must be at least this fraction farther along the rays")
    ap.add_argument("--float-max-back", type=float, default=6.0, help="... and at most this many times the sheet's distance (DepthAnything drew the bus front at 1/4.2 of its distance)")
    ap.add_argument("--float-gap", type=float, default=0.5, help="a ray hit counts when within this of the plane's tiles (m)")
    ap.add_argument("--float-support", type=float, default=0.5, help="fraction of the sheet's rays that must hit the plane's tiles")
    ap.add_argument("--float-colour", type=float, default=20.0, help="median colour residual (0-255, after a common offset) allowed between the sheet and the plane along the rays")
    ap.add_argument("--float-min-tiles", type=int, default=12)
    ap.add_argument("--float-block", type=float, default=0.5, help="a wall match is refused when more than this fraction of the rays cross another plane on the way (duplicates of the same wall from other keyframes also count, hence not lower)")
    ap.add_argument("--float-verbose", action="store_true", help="print every floater decision")
    ap.add_argument("--cell", type=float, default=0.10, help="grid cell (m) for rasterising merged surfaces; 0 keeps raw tiles")
    ap.add_argument("--poses", default=None, help="poses file (default burst_poses_fixed.npy if present, else burst_poses.npy)")
    ap.add_argument("--scales", default=None, help="per-burst depth scales (default burst_scales.npy if present)")
    ap.add_argument("--splat-depth", action="store_true", help="read each keyframe's depth from <map>/splat_depth/burst_NNNN.npz (splat_depth.py: depth re-derived from the splat world, owned pixels only) instead of DepthAnything; depth-placed sheets then count as exact")
    ap.add_argument("--rebuild", action="store_true", help="ignore the per-burst cache")
    return ap


def default_args(**over):
    """plane_model's defaults as a Namespace, with overrides (cam_h must be set by the caller)."""
    args = build_parser().parse_args([])
    for k, v in over.items():
        setattr(args, k, v)
    return args


def load_poses_scales(md, args, log=print):
    """Poses (burst_poses_fixed.npy when present, else burst_poses.npy, or --poses) and the
    per-burst depth scales (burst_scales.npy or --scales; ones otherwise)."""
    pose_file = Path(args.poses) if args.poses else (md / "burst_poses_fixed.npy" if (md / "burst_poses_fixed.npy").exists() else md / "burst_poses.npy")
    poses = np.load(pose_file).astype(np.float64)
    log(f"poses from {pose_file}")
    scales = None                                   # build_world then derives them from the keyframes' own hints
    if args.scales or (md / "burst_scales.npy").exists():
        sf = Path(args.scales) if args.scales else md / "burst_scales.npy"
        scales = np.load(sf).astype(np.float64)
        log(f"per-burst depth scales from {sf}: " + " ".join(f"{v:.2f}" for v in scales))
    return poses, scales, pose_file


def scales_from_hints(md, bursts, reach=10, log=print):
    """Per-burst DepthAnything scale when fit_walk has not written burst_scales.npy (the live
    map): the median of the keyframe's own hints (distance of each exactly placed plane over
    the distance DepthAnything gave the same region), else the nearest keyframe's within
    `reach` in sequence, else 1."""
    hint = {}
    for b in bursts:
        p = md / "planes_cache" / f"burst_{b:04d}.npz"
        if not p.exists():
            continue
        try:
            pl = np.load(p, allow_pickle=False)["planes_cam"]
        except Exception:
            continue
        if pl.ndim == 2 and pl.shape[1] > 6 and len(pl):
            h = pl[(pl[:, 5] >= 2) & np.isfinite(pl[:, 6]), 6]
            h = h[(h > 0.3) & (h < 3.0)]
            if len(h):
                hint[int(b)] = float(np.median(h))
    scales = np.ones((max(bursts) + 1) if len(bursts) else 0)
    for b in bursts:
        if b in hint:
            scales[b] = hint[b]
        else:
            near = [j for j in hint if abs(j - b) <= reach]
            if near:
                scales[b] = hint[min(near, key=lambda j: abs(j - b))]
    scales = np.clip(scales, 0.4, 2.5)
    if hint:
        v = list(hint.values())
        log(f"depth scales from {len(hint)} keyframes' own stereo/contact hints (median {np.median(v):.2f}, {min(v):.2f}..{max(v):.2f}); "
            f"{len(bursts) - len(hint)} keyframes take a neighbour's")
    return scales


def build_world(md, bursts, poses, scales, args, log=print):
    """The whole chain for the given keyframes: per-keyframe planes (cached) -> closer-view
    veto -> floaters -> merge across keyframes.  Returns the arrays planes_world.npz holds,
    or None when no keyframe gave planes.  scales None: per-burst depth scales from the
    keyframes' own hints (scales_from_hints)."""
    if scales is None:
        scales = scales_from_hints(md, bursts, log=log)
    per_burst = []
    for b in bursts:
        try:
            r = burst_planes(md, b, poses[b], args, log=log, depth_scale=float(scales[b]) if b < len(scales) else 1.0)
        except SystemExit as e:
            log(f"burst {b}: skipped ({e})"); r = None
        if r is not None:
            per_burst.append(r)
    if not per_burst:
        return None
    K_work, hw = working_intrinsics(md, int(per_burst[0]["burst"]), args)
    if not args.no_veto:
        per_burst = closer_view_veto(per_burst, K_work, hw, args.block, args, log=log)
    floaters = [] if args.no_floaters else find_floaters(per_burst, K_work, hw, args.block, args, log=log)
    quads, cols, gid, bb, surf = merge_across(per_burst, args, log=log, floaters=floaters)
    return dict(quads=quads, cols=cols, gid=gid, burst=bb, surfaces=surf,
                cams=np.array([p["cam"] for p in per_burst]), yaws=np.array([p["yaw"] for p in per_burst]),
                pitches=np.array([p["pitch"] for p in per_burst]), bursts=np.array([int(p["burst"]) for p in per_burst]))


def save_world(md, world, map_name, log=print, ply=True, png=True):
    """planes_world.npz (+ .ply and the top-down png) from build_world's result."""
    np.savez_compressed(md / "planes_world.npz", **world)
    if ply:
        write_ply(md / "planes_world.ply", world["quads"], world["cols"])
    if png:
        topdown(md / "planes_topdown.png", world["quads"], world["gid"], world["cams"], map_name)
    surf = world["surfaces"]
    multi = int((surf[:, 5] >= 2).sum())
    log(f"{len(world['quads']):,} tiles on {len(surf)} surfaces ({multi} seen from more than one burst), "
        f"{surf[:, 4].sum():.0f} m² of plane")


def main():
    args = build_parser().parse_args()
    md = Path(args.maps_dir) / args.map
    if args.cam_h is None:
        args.cam_h = G.camera_height(md)
    all_b = sorted(int(p.name[6:]) for p in (md / "frames").glob("burst_*") if (p / "depth.npz").exists())
    bursts = [int(x) for x in args.bursts.split(",")] if args.bursts else all_b
    t0 = time.time()
    poses, scales, _ = load_poses_scales(md, args)
    world = build_world(md, bursts, poses, scales, args)
    if world is None:
        raise SystemExit("no planes at all")
    save_world(md, world, args.map)
    print(f"  in {time.time() - t0:.0f}s")
    print(f"-> {md / 'planes_world.npz'}, {md / 'planes_world.ply'}, {md / 'planes_topdown.png'}")
    print(f"   fly through it:  python fly_planes.py --map {args.map}")


if __name__ == "__main__":
    main()
