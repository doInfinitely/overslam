#!/usr/bin/env python3
"""Binocular cue: triangulate features between neighbouring keyframes.

  py -3.12 stereo_points.py --map kingsrow3_stream --maps-dir D:\\maps

Consecutive keyframes are about a metre apart and their relative pose is
known from the odometry and the mouse track, so every feature matched
between a keyframe and its neighbours can be triangulated into a metric
point.  That is depth that owes nothing to DepthAnything: it pins the scale
of every textured wall, not only walls whose floor contact is visible, and
it exposes a mirage directly (points at twice the sheet's depth).

For each keyframe the frame is matched (SIFT, ratio test) against the
neighbours within --span whose camera is 0.6..5 m away and turned less than
45 degrees.  Matches must sit on the epipolar line the poses predict
(--epi px), triangulate in front of both cameras with a parallax angle of
at least --parallax degrees, and reproject within --reproj px.  The points
are written per keyframe to frames/burst_NNNN/stereo.npz in that keyframe's
camera frame (xc, with their pixel uv, parallax and reprojection error);
plane_model.py reads them.  Run it after stream_map.py and again after
fit_walk.py once the poses moved.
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
import plane_model as PM


def rot_world_to_cam(yaw, pitch):
    """R with X_cam = R (X_world - C)."""
    return np.stack([PM.world_to_cam(e, yaw, pitch, np.zeros(3)) for e in np.eye(3)], 1)


def load_mask(md, H, W):
    """HUD + weapon mask (True = do not use), or an empty one."""
    m = np.zeros((H, W), bool)
    p = md / "masks.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        shape = tuple(int(v) for v in z["shape"]) if "shape" in z.files else None
        for key in ("any", "hud", "gun"):
            if key not in z.files:
                continue
            a = np.asarray(z[key])
            if a.ndim == 1 and shape is not None:
                if a.size < shape[0] * shape[1]:                 # make_masks packs the bits
                    a = np.unpackbits(a.astype(np.uint8))[:shape[0] * shape[1]]
                a = a.reshape(shape)
            a = (a > 0).astype(np.uint8)
            if a.shape != (H, W):
                a = cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)
            m |= a > 0
    # the ammo ring under the crosshair (plane_model's FLOOR_EXCLUDE_BOXES) and the frame edge
    m[int(0.78 * H):int(0.95 * H), int(0.45 * W):int(0.54 * W)] = True
    m = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return m


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--poses", default=None, help="poses file (default burst_poses_fixed.npy if present, else burst_poses.npy)")
    ap.add_argument("--span", type=int, default=3, help="match a keyframe with neighbours up to this far in sequence")
    ap.add_argument("--min-base", type=float, default=0.6); ap.add_argument("--max-base", type=float, default=5.0)
    ap.add_argument("--max-turn", type=float, default=45.0, help="degrees")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test")
    ap.add_argument("--epi", type=float, default=3.0, help="epipolar distance allowed (px)")
    ap.add_argument("--reproj", type=float, default=2.0, help="reprojection error allowed (px)")
    ap.add_argument("--parallax", type=float, default=1.5, help="minimum parallax angle (degrees)")
    ap.add_argument("--z-max", type=float, default=40.0)
    ap.add_argument("--max-fix", type=float, default=12.0, help="accept the matches' relative rotation when it is within this many degrees of the track's")
    ap.add_argument("--features", type=int, default=4000)
    ap.add_argument("--verbose", action="store_true")
    return ap


def default_args(**over):
    args = build_parser().parse_args([])
    for k, v in over.items():
        setattr(args, k, v)
    return args


def keyframe_cam(pose, cam_h, K):
    """Camera record of a keyframe pose (x, y, z, yaw, pitch) for pair_points."""
    C = np.array([pose[0], cam_h + float(pose[1]), pose[2]])          # pose y = floor height under the camera
    R = rot_world_to_cam(float(pose[3]), float(pose[4]))
    return dict(C=C, R=R, P=K @ np.hstack([R, -R @ C[:, None]]), yaw=float(pose[3]))


def pair_points(ca, cb, fa, fb, K, Ki, bf, args):
    """Triangulated matches between keyframe a and keyframe b: feats (pts, des) and camera
    records from keyframe_cam.  Returns None (too few) or a dict with Xa/Xb (points in each
    camera's frame), xa/xb (pixels), ia/ib (feature indices), par, err, X (world), base,
    refined (relative rotation taken from the matches) and rot_diff."""
    base = float(np.linalg.norm(cb["C"] - ca["C"]))
    turn = abs((math.degrees(cb["yaw"] - ca["yaw"]) + 180) % 360 - 180)
    if not (args.min_base <= base <= args.max_base) or turn > args.max_turn:
        return None
    pa, da = fa; pb, db = fb
    if da is None or db is None or len(pa) < 20 or len(pb) < 20:
        return None
    m = bf.knnMatch(da, db, k=2)
    good = [mm[0] for mm in m if len(mm) == 2 and mm[0].distance < args.ratio * mm[1].distance]
    if len(good) < 12:
        return None
    ia = np.array([g_.queryIdx for g_ in good]); ib = np.array([g_.trainIdx for g_ in good])
    xa = pa[ia]; xb = pb[ib]
    # relative pose the track predicts (X_b = R_rel X_a + t_rel)
    R_rel = cb["R"] @ ca["R"].T; t_rel = cb["R"] @ (ca["C"] - cb["C"])
    # the matches themselves fix the relative rotation and the direction of the
    # step far better than a 1-degree mouse track; the odometry gives the length
    refined = False; rot_diff = float("nan")
    try:
        E, inl = cv2.findEssentialMat(xa, xb, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
    except cv2.error:                       # OpenCV 5.1 asserts in solvePoly on degenerate matches
        E, inl = None, None
    if E is not None and E.shape == (3, 3) and inl is not None and inl.sum() >= 15:
        try:
            n_in, R_est, t_est, pose_inl = cv2.recoverPose(E, xa, xb, K, mask=inl.copy())
        except cv2.error:
            n_in = 0; R_est = t_est = pose_inl = None
        if n_in >= 15:                      # (a failed recoverPose left t_est None and crashed on .ravel below)
            t_est = t_est.ravel()
            rd = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(R_est @ R_rel.T) - 1) / 2))))
            dir_diff = math.degrees(math.acos(min(1.0, max(-1.0, float(t_est @ t_rel) / max(np.linalg.norm(t_rel), 1e-9)))))
            if rd < args.max_fix and dir_diff < 30.0:
                R_rel, t_rel = R_est, t_est * base
                refined = True; rot_diff = rd
                ok = pose_inl.ravel() > 0
    if not refined:
        tx = np.array([[0, -t_rel[2], t_rel[1]], [t_rel[2], 0, -t_rel[0]], [-t_rel[1], t_rel[0], 0]])
        F = Ki.T @ (tx @ R_rel) @ Ki
        ha = np.c_[xa, np.ones(len(xa))]; hb = np.c_[xb, np.ones(len(xb))]
        l_b = ha @ F.T
        d_epi = np.abs(np.sum(hb * l_b, 1)) / np.maximum(np.hypot(l_b[:, 0], l_b[:, 1]), 1e-9)
        ok = d_epi < args.epi
    if ok.sum() < 8:
        return None
    xa, xb = xa[ok], xb[ok]; ia, ib = ia[ok], ib[ok]
    # triangulate in camera a's frame, then express in b's
    P_a = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P_b = K @ np.hstack([R_rel, t_rel[:, None]])
    Xh = cv2.triangulatePoints(P_a, P_b, xa.T, xb.T)
    Xa = (Xh[:3] / Xh[3]).T; Xb = (R_rel @ Xa.T).T + t_rel
    X = (ca["R"].T @ Xa.T).T + ca["C"]
    front = (Xa[:, 2] > 0.5) & (Xb[:, 2] > 0.5) & (Xa[:, 2] < args.z_max)
    # reprojection
    pa_ = (K @ Xa.T).T; pa_ = pa_[:, :2] / np.maximum(pa_[:, 2:3], 1e-9)
    pb_ = (K @ Xb.T).T; pb_ = pb_[:, :2] / np.maximum(pb_[:, 2:3], 1e-9)
    err = np.maximum(np.linalg.norm(pa_ - xa, axis=1), np.linalg.norm(pb_ - xb, axis=1))
    # parallax angle between the two rays
    ra = (X - ca["C"]); rb = (X - cb["C"])
    cosang = np.sum(ra * rb, 1) / np.maximum(np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1), 1e-9)
    par = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    keep = front & (err < args.reproj) & (par >= args.parallax)
    if keep.sum() < 5:
        return None
    return dict(Xa=Xa[keep], Xb=Xb[keep], xa=xa[keep], xb=xb[keep], ia=ia[keep], ib=ib[keep], par=par[keep], err=err[keep],
                X=X[keep], base=base, n_good=len(good), n_ok=int(ok.sum()), refined=refined, rot_diff=rot_diff)


def main():
    args = build_parser().parse_args()

    md = Path(args.maps_dir) / args.map
    if args.cam_h is None:
        args.cam_h = G.camera_height(md)
    pose_file = Path(args.poses) if args.poses else (md / "burst_poses_fixed.npy" if (md / "burst_poses_fixed.npy").exists() else md / "burst_poses.npy")
    poses = np.load(pose_file).astype(np.float64)
    bursts = sorted(int(p.name[6:]) for p in (md / "frames").glob("burst_*") if (p / "f00.jpg").exists())
    if len(bursts) < 2:
        raise SystemExit("need at least two keyframes")
    t0 = time.time()
    f0 = cv2.imread(str(md / "frames" / f"burst_{bursts[0]:04d}" / "f00.jpg"))
    H, W = f0.shape[:2]
    K = G.intrinsics(G.focal_from_fov(args.fov, W), W, H); Ki = np.linalg.inv(K)
    mask = load_mask(md, H, W)
    use_mask = (~mask).astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=args.features)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    print(f"{len(bursts)} keyframes, poses from {pose_file.name}, camera {args.cam_h:.2f} m up, {int(mask.mean() * 100)}% of the frame masked")

    feats = {}
    cams = {}
    for b in bursts:
        g = cv2.imread(str(md / "frames" / f"burst_{b:04d}" / "f00.jpg"), cv2.IMREAD_GRAYSCALE)
        kp, des = sift.detectAndCompute(g, use_mask)
        feats[b] = (np.array([k.pt for k in kp], np.float64).reshape(-1, 2), des)
        cams[b] = keyframe_cam(poses[b], args.cam_h, K)
    print(f"features: median {int(np.median([len(f[0]) for f in feats.values()]))} per keyframe  ({time.time() - t0:.0f}s)")

    per_kf = {b: [] for b in bursts}
    n_pairs = 0; n_pts = 0; fixes = []
    links = []            # (frame a, feature ia, frame b, feature ib, world xyz) for the bundle adjustment
    idx = {b: i for i, b in enumerate(bursts)}
    for a in bursts:
        for b in bursts:
            if not (0 < idx[b] - idx[a] <= args.span):
                continue
            r = pair_points(cams[a], cams[b], feats[a], feats[b], K, Ki, bf, args)
            if r is None:
                continue
            Xa, Xb, xa, xb, ia, ib, par, err, X = r["Xa"], r["Xb"], r["xa"], r["xb"], r["ia"], r["ib"], r["par"], r["err"], r["X"]
            keep = np.ones(len(Xa), bool); base = r["base"]; good = range(r["n_good"]); ok = np.ones(r["n_ok"], bool); refined = r["refined"]
            if refined:
                fixes.append(r["rot_diff"])
            n_pairs += 1; n_pts += int(keep.sum())
            links.append(np.c_[np.full(keep.sum(), a), ia[keep], np.full(keep.sum(), b), ib[keep], X[keep]])
            per_kf[a].append(np.c_[Xa[keep], xa[keep], par[keep], err[keep], np.full(keep.sum(), b)])
            per_kf[b].append(np.c_[Xb[keep], xb[keep], par[keep], err[keep], np.full(keep.sum(), a)])
            if args.verbose:
                print(f"  kf{a}-kf{b}: base {base:.1f} m, {len(good)} matches, {int(ok.sum())} consistent, {int(keep.sum())} points, "
                      f"depth median {np.median(Xa[keep, 2]):.1f} m, parallax median {np.median(par[keep]):.1f} deg"
                      + (f", pose refined by {fixes[-1]:.1f} deg" if refined else ", track pose"))
    summary = {}
    for b in bursts:
        if per_kf[b]:
            arr = np.concatenate(per_kf[b])
            np.savez_compressed(md / "frames" / f"burst_{b:04d}" / "stereo.npz", xc=arr[:, :3].astype(np.float32), uv=arr[:, 3:5].astype(np.float32),
                                parallax=arr[:, 5].astype(np.float32), err=arr[:, 6].astype(np.float32), partner=arr[:, 7].astype(np.int32))
            summary[b] = int(len(arr))
        else:
            p = md / "frames" / f"burst_{b:04d}" / "stereo.npz"
            if p.exists():
                p.unlink()
            summary[b] = 0
    # tracks: the same feature seen from several keyframes, linked through the pairs
    if links:
        L = np.concatenate(links)
        node = {}
        def nid(f, i):
            k = (int(f), int(i))
            if k not in node:
                node[k] = len(node)
            return node[k]
        pa_ = np.array([nid(f, i) for f, i in L[:, [0, 1]]]); pb_ = np.array([nid(f, i) for f, i in L[:, [2, 3]]])
        parent = np.arange(len(node))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for u_, v_ in zip(pa_, pb_):
            ru, rv = find(u_), find(v_)
            if ru != rv:
                parent[ru] = rv
        roots = np.array([find(i) for i in range(len(node))])
        _, track_of = np.unique(roots, return_inverse=True)
        n_tracks = int(track_of.max()) + 1
        obs_kf = np.empty(len(node), np.int32); obs_uv = np.empty((len(node), 2), np.float32)
        for (f, i), n_ in node.items():
            obs_kf[n_] = f; obs_uv[n_] = feats[f][0][i]
        # a track's start point: the mean of its pairwise triangulations
        xyz = np.zeros((n_tracks, 3)); cnt = np.zeros(n_tracks)
        for row, (u_, v_) in enumerate(zip(pa_, pb_)):
            t_ = track_of[u_]; xyz[t_] += L[row, 4:7]; cnt[t_] += 1
        xyz /= np.maximum(cnt, 1)[:, None]
        # drop tracks that see one keyframe twice (a wrong link) or sprawl over too many keyframes
        bad = np.zeros(n_tracks, bool)
        for t_ in range(n_tracks):
            fr = obs_kf[track_of == t_]
            if len(np.unique(fr)) != len(fr) or (fr.max() - fr.min()) > 2 * args.span + 1:
                bad[t_] = True
        keep_obs = ~bad[track_of]
        np.savez_compressed(md / "stereo_tracks.npz", obs_kf=obs_kf[keep_obs], obs_track=track_of[keep_obs].astype(np.int32),
                            obs_uv=obs_uv[keep_obs], track_xyz=xyz.astype(np.float32), poses=str(pose_file.name))
        n_obs = int(keep_obs.sum()); per_track = np.bincount(track_of[keep_obs])
        print(f"tracks: {int((per_track >= 2).sum()):,} points seen from 2+ keyframes ({int((per_track >= 3).sum()):,} from 3+), {n_obs:,} observations; "
              f"{int(bad.sum())} tracks dropped as inconsistent -> stereo_tracks.npz")
    counts = np.array(list(summary.values()))
    print(f"{n_pairs} keyframe pairs, {n_pts:,} triangulated matches -> per keyframe median {int(np.median(counts))} points, "
          f"{int((counts < 20).sum())} keyframes with fewer than 20  ({time.time() - t0:.0f}s)")
    if fixes:
        fx = np.array(fixes)
        print(f"relative rotation refined from the matches in {len(fx)} pairs: the track was off by median {np.median(fx):.1f} deg, 90th pct {np.percentile(fx, 90):.1f} deg")
    (md / "stereo_summary.json").write_text(json.dumps(dict(points=summary, poses=str(pose_file.name)), indent=1))


if __name__ == "__main__":
    main()
