#!/usr/bin/env python3
"""Where the map says Mei stands, against where the odometry says.

Every keyframe with stereo points is a set of landmarks: a 3D point in the world (its
triangulated position placed with the keyframe's pose) and the SIFT descriptor of the
pixel it was seen at.  A live frame is matched against the landmarks of the keyframes
near the odometry pose that look roughly the same way; the matches fix the camera
position by resection.  Two solutions are made:

  known-R   the rotation is taken from the mouse yaw and the pitch vote (they are good
            to a degree), so each match is a ray in the world through its landmark and the
            position is where the rays meet (RANSAC on pairs, then a weighted least-squares
            intersection over the inliers).  Three unknowns: works from a handful of points.
  PnP       the six-degree solve (cv2.solvePnPRansac) over the same matches; its yaw
            against the mouse yaw tells how far the heading has drifted.

The displacement reloc - odometry is the drift the floor odometry accumulated since the
landmarks were made (small against recent keyframes, the loop-closure error against old
ones).  Nothing is corrected here: this is the measurement that a filter will consume.

Offline check, leave-one-out over a finished map whose poses were bundle-adjusted:

  python3 relocalize.py --map kingsrow3_stream --maps-dir /mnt/d/maps \\
      --map-poses burst_poses_fixed.npy --query-poses burst_poses_log.npy

builds the landmarks from the fixed poses, relocalizes every keyframe's own image from its
odometry (log) pose, and compares reloc - fixed (the relocalizer's error) with log - fixed
(the odometry's drift)."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carto_geom as G
import stereo_points as SP


def yaw_pitch_of(R):
    """Yaw (right-turn positive from north) and pitch (up positive) of a world-to-camera R."""
    f = R.T @ np.array([0.0, 0.0, 1.0])              # the camera's forward axis in the world
    return math.atan2(f[0], f[2]) % (2 * math.pi), math.asin(float(np.clip(f[1], -1, 1)))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LandmarkBank:
    """Landmarks of the keyframes that have stereo points: world positions + SIFT descriptors."""

    def __init__(self, md, cam_h, fov=103.0, features=4000, max_err=3.0):
        self.md = Path(md); self.cam_h = float(cam_h); self.fov = float(fov); self.max_err = float(max_err)
        self.sift = cv2.SIFT_create(nfeatures=int(features)); self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.K = None; self.Ki = None; self.use_mask = None; self.W = self.H = None
        self.kf = {}                                  # k -> dict(X, des, C, yaw)

    def _setup(self, g):
        H, W = g.shape
        self.H, self.W = H, W
        self.K = G.intrinsics(G.focal_from_fov(self.fov, W), W, H); self.Ki = np.linalg.inv(self.K)
        self.use_mask = (~SP.load_mask(self.md, H, W)).astype(np.uint8) * 255

    def features(self, g):
        if self.K is None:
            self._setup(g)
        kp, des = self.sift.detectAndCompute(g, self.use_mask)
        return np.array([p.pt for p in kp], np.float64).reshape(-1, 2), des

    def add_keyframe(self, k, pose):
        """(Re)build keyframe k's landmarks from frames/burst_k/{f00.jpg, stereo.npz} and its pose.
        Returns the number of landmarks (0 when the keyframe has no usable stereo points)."""
        k = int(k)
        d = self.md / "frames" / f"burst_{k:04d}"
        sp = d / "stereo.npz"
        if not sp.exists():
            self.kf.pop(k, None); return 0
        s = np.load(sp)
        xc = s["xc"].astype(np.float64); uv = s["uv"].astype(np.float64)
        keep = np.isfinite(xc).all(1) & (xc[:, 2] > 0.3)
        if "err" in s.files:
            keep &= s["err"] <= self.max_err
        xc, uv = xc[keep], uv[keep]
        if len(xc) < 4:
            self.kf.pop(k, None); return 0
        g = cv2.imread(str(d / "f00.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            self.kf.pop(k, None); return 0
        pts, des = self.features(g)
        if des is None or not len(pts):
            self.kf.pop(k, None); return 0
        # the stereo points sit on SIFT keypoints of this very image (same detector, same mask):
        # pair each one with the keypoint under it
        from scipy.spatial import cKDTree
        dist, idx = cKDTree(pts).query(uv, distance_upper_bound=0.75)
        ok = np.isfinite(dist)
        if ok.sum() < 4:
            self.kf.pop(k, None); return 0
        cam = SP.keyframe_cam(pose, self.cam_h, self.K)
        X = cam["C"] + xc[ok] @ cam["R"]                 # X_world = C + R^T x_cam
        self.kf[k] = dict(X=X.astype(np.float32), des=des[idx[ok]].astype(np.float32), C=cam["C"].copy(), yaw=float(pose[3]),
                          xc=xc[ok].astype(np.float32), uv=uv[ok].astype(np.float32), pose=np.asarray(pose, np.float64).copy())
        return int(ok.sum())

    def place(self, k, pose):
        """Keyframe k's landmarks in the world under another pose for it (they ride with the camera)."""
        cam = SP.keyframe_cam(pose, self.cam_h, self.K)
        return cam["C"] + self.kf[k]["xc"].astype(np.float64) @ cam["R"]

    def total(self):
        return int(sum(len(v["X"]) for v in self.kf.values()))

    def candidates(self, pose, radius=25.0, max_turn=75.0, exclude=()):
        x, z, yaw = float(pose[0]), float(pose[2]), float(pose[3])
        out = []
        for k, v in self.kf.items():
            if k in exclude:
                continue
            if math.hypot(v["C"][0] - x, v["C"][2] - z) <= radius and abs(math.degrees(wrap(v["yaw"] - yaw))) <= max_turn:
                out.append(k)
        return out

    def relocalize(self, img, pose, radius=25.0, max_turn=75.0, ratio=0.75, px_thr=6.0, exclude=(), feats=None, min_inliers=8, max_jump=20.0):
        """img: BGR or grey frame at the keyframes' size.  pose: the odometry's (x, y_floor, z, yaw, pitch).
        Returns None when no keyframe is in reach, else a dict: ok, pos (the position the
        landmarks give, PnP's when it agrees with the known-rotation one within 3 m, else the
        known-rotation one), odo (the odometry camera centre), d = pos - odo, n_inliers,
        keyframes {k: inliers}, rms_px, weak (under 12 inliers), method, and pnp {...} when the
        six-degree solve worked.  ok is False with too few agreeing matches, or when the
        answer is more than max_jump m from the odometry (a wrong solution, not drift: on
        kingsrow3_stream every 6-inlier answer 20-440 m out was one)."""
        t0 = time.time()
        cand = self.candidates(pose, radius, max_turn, exclude)
        if not cand:
            return None
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pts, des = feats if feats is not None else self.features(g)
        n_land = int(sum(len(self.kf[k]["X"]) for k in cand))
        res = dict(ok=False, n_candidates=len(cand), n_landmarks=n_land, n_matches=0, n_inliers=0, keyframes={}, seconds=0.0)
        if des is None or len(pts) < 8 or n_land < 8:
            res["seconds"] = time.time() - t0; return res
        # matched keyframe by keyframe: the same point triangulated in two keyframes is in the
        # bank twice with near-identical descriptors, and a ratio test over the whole bank
        # would throw every such match away (a third of them, on kingsrow3_stream)
        des32 = des.astype(np.float32); us = []; Xs = []; owns = []
        for k in cand:
            kf = self.kf[k]
            if len(kf["X"]) < 2:
                continue
            m = self.bf.knnMatch(des32, kf["des"], k=2)
            good = [mm[0] for mm in m if len(mm) == 2 and mm[0].distance < ratio * mm[1].distance]
            if not good:
                continue
            us.append(pts[[g_.queryIdx for g_ in good]]); Xs.append(kf["X"][[g_.trainIdx for g_ in good]].astype(np.float64)); owns.append(np.full(len(good), k))
        res["n_matches"] = int(sum(len(v) for v in us))
        if res["n_matches"] < 8:
            res["seconds"] = time.time() - t0; return res
        u = np.concatenate(us); Xm = np.concatenate(Xs); own = np.concatenate(owns)
        C_odo = np.array([pose[0], self.cam_h + float(pose[1]), pose[2]], np.float64)
        R = SP.rot_world_to_cam(float(pose[3]), float(pose[4]))
        # known rotation: each match is a world ray through its landmark
        rays_c = (np.c_[u, np.ones(len(u))] @ self.Ki.T); rays_c /= np.linalg.norm(rays_c, axis=1, keepdims=True)
        rays_w = rays_c @ R                                # d_world = R^T d_cam
        C, inl = self._resect_known_R(Xm, rays_w, u, R, px_thr)
        res["seconds"] = time.time() - t0
        if C is None or inl.sum() < min_inliers:
            res["n_inliers"] = int(0 if C is None else inl.sum()); return res
        res.update(n_inliers=int(inl.sum()), known_r=C.tolist(), odo=C_odo.tolist(), rms_px=float(np.sqrt(np.mean(self._reproj(Xm[inl], u[inl], R, C) ** 2))),
                   weak=bool(inl.sum() < 12))
        ks, cnt = np.unique(own[inl], return_counts=True)
        res["keyframes"] = {int(a): int(b) for a, b in zip(ks, cnt)}
        pos = C; method = "known-R"
        # the six-degree solve on the same matches: its heading against the mouse heading
        if inl.sum() >= 12:
            try:
                # the world frame (x east, y up, z north) is left-handed, so world-to-camera is a
                # reflection as far as OpenCV is concerned: solve in the mirrored world (x -> -x)
                # and mirror the answer back
                M = np.diag([-1.0, 1.0, 1.0])
                ok, rvec, tvec, pin = cv2.solvePnPRansac(np.ascontiguousarray((Xm[inl] @ M).reshape(-1, 1, 3)), np.ascontiguousarray(u[inl].reshape(-1, 1, 2)), self.K, None,
                                                         iterationsCount=300, reprojectionError=px_thr, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
                if ok and pin is not None and len(pin) >= 8:
                    Rp, _ = cv2.Rodrigues(rvec); Cp = (-Rp.T @ tvec).ravel() @ M; Rp = Rp @ M
                    yaw_p, pitch_p = yaw_pitch_of(Rp)
                    res["pnp"] = dict(pos=Cp.tolist(), d=(Cp - C_odo).tolist(), n_inliers=int(len(pin)),
                                      yaw_diff_deg=math.degrees(wrap(yaw_p - float(pose[3]))), pitch_diff_deg=math.degrees(pitch_p - float(pose[4])))
                    if np.linalg.norm(Cp - C) < 3.0:
                        pos = Cp; method = "pnp"
            except cv2.error:
                pass
        jump = float(math.hypot(pos[0] - C_odo[0], pos[2] - C_odo[2]))
        res.update(pos=pos.tolist(), d=(pos - C_odo).tolist(), method=method, ok=bool(jump <= max_jump and abs(pos[1] - C_odo[1]) <= 5.0))
        res["seconds"] = time.time() - t0
        return res

    def _reproj(self, X, u, R, C):
        xc = (X - C) @ R.T
        z = np.where(np.abs(xc[:, 2]) < 1e-6, 1e-6, xc[:, 2])
        p = (xc / z[:, None]) @ self.K.T
        e = np.linalg.norm(p[:, :2] - u, axis=1)
        return np.where(xc[:, 2] > 0.3, e, 1e6)         # a landmark behind the camera never counts as an inlier

    @staticmethod
    def _meet(X, d, w=None):
        """Least-squares point nearest the lines X_i + t d_i (d unit), weights w."""
        n = len(X)
        w = np.ones(n) if w is None else w
        P = np.eye(3)[None] - d[:, :, None] * d[:, None, :]             # I - d d^T
        A = (P * w[:, None, None]).sum(0) + 1e-9 * np.eye(3)
        b = np.einsum("nij,nj->i", P * w[:, None, None], X)
        try:
            return np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None

    def _resect_known_R(self, X, d, u, R, px_thr, iters=200, seed=0):
        n = len(X)
        rng = np.random.default_rng(seed)
        best = None; best_inl = np.zeros(n, bool)
        for _ in range(min(iters, n * (n - 1) // 2 if n < 20 else iters)):
            i, j = rng.choice(n, 2, replace=False)
            if abs(float(d[i] @ d[j])) > 0.9995:                        # (nearly) the same ray: no intersection
                continue
            C = self._meet(X[[i, j]], d[[i, j]])
            if C is None:
                continue
            inl = self._reproj(X, u, R, C) <= px_thr
            if inl.sum() > best_inl.sum():
                best, best_inl = C, inl
        if best is None or best_inl.sum() < 3:
            return None, best_inl
        C, inl = best, best_inl
        for _ in range(3):                                              # refine on the inliers, re-select
            C2 = self._meet(X[inl], d[inl])
            if C2 is None:
                break
            inl2 = self._reproj(X, u, R, C2) <= px_thr
            if inl2.sum() < inl.sum():
                break
            C, inl = C2, inl2
        return C, inl


def compass(dx, dz):
    """Direction of a horizontal displacement (x east, z north) as a compass word."""
    if math.hypot(dx, dz) < 1e-6:
        return "-"
    a = (math.degrees(math.atan2(dx, dz)) + 360) % 360
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((a + 22.5) // 45) % 8]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--map-poses", default="burst_poses.npy", help="poses the landmarks are placed with")
    ap.add_argument("--query-poses", default=None, help="poses the queries start from (default: the map poses)")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--radius", type=float, default=25.0); ap.add_argument("--max-turn", type=float, default=75.0)
    ap.add_argument("--exclude-span", type=int, default=3, help="leave out the landmarks of keyframes this close in sequence to the query (they were triangulated with it)")
    ap.add_argument("--px", type=float, default=6.0, help="inlier reprojection threshold (px)")
    ap.add_argument("--out", default=None, help="write the per-keyframe table as JSON here")
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md, 1.32)
    Pm = np.load(md / a.map_poses).astype(np.float64)
    Pq = np.load(md / a.query_poses).astype(np.float64) if a.query_poses else Pm
    bank = LandmarkBank(md, cam_h, a.fov)
    t0 = time.time(); n_land = 0
    for k in range(len(Pm)):
        n_land += bank.add_keyframe(k, Pm[k])
    print(f"{a.map}: {len(bank.kf)} keyframes with landmarks, {n_land} landmarks, camera {cam_h:.2f} m ({time.time() - t0:.0f}s)")
    rows = []
    for k in range(len(Pq)):
        g = cv2.imread(str(md / "frames" / f"burst_{k:04d}" / "f00.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        excl = set(range(k - a.exclude_span, k + a.exclude_span + 1))
        r = bank.relocalize(g, Pq[k], radius=a.radius, max_turn=a.max_turn, px_thr=a.px, exclude=excl)
        truth = np.array([Pm[k][0], cam_h + Pm[k][1], Pm[k][2]])
        odo = np.array([Pq[k][0], cam_h + Pq[k][1], Pq[k][2]])
        row = dict(k=k, drift=float(np.hypot(*(odo - truth)[[0, 2]])), n=0)
        if r and r.get("ok"):
            C = np.array(r["pos"]); row.update(n=r["n_inliers"], err=float(np.hypot(*(C - truth)[[0, 2]])), err_y=float(C[1] - truth[1]),
                                               d=float(np.hypot(r["d"][0], r["d"][2])), kfs=len(r["keyframes"]), rms=r["rms_px"], s=r["seconds"])
            if "pnp" in r:
                Cp = np.array(r["pnp"]["pos"]); row.update(err_pnp=float(np.hypot(*(Cp - truth)[[0, 2]])), yaw_pnp=r["pnp"]["yaw_diff_deg"],
                                                           yaw_true=math.degrees(wrap(Pm[k][3] - Pq[k][3])))
        elif r:
            row["n"] = 0; row["matches"] = r["n_matches"]
        rows.append(row)
        if r and r.get("ok"):
            print(f"  kf {k:3d}: odometry off by {row['drift']:.2f} m; reloc {r['n_inliers']:3d} pts from {len(r['keyframes'])} kf -> err {row['err']:.2f} m"
                  + (f", PnP err {row['err_pnp']:.2f} m, yaw {row['yaw_pnp']:+.1f}° (truth {row['yaw_true']:+.1f}°)" if "err_pnp" in row else "") + f"  ({r['seconds']:.1f}s)")
        else:
            why = "no keyframe in reach" if r is None else f"{r['n_matches']} matches"
            print(f"  kf {k:3d}: odometry off by {row['drift']:.2f} m; no fix ({why})")
    ok = [r for r in rows if r["n"]]
    if ok:
        drift = np.array([r["drift"] for r in ok]); err = np.array([r["err"] for r in ok])
        print(f"\n{len(ok)} of {len(rows)} keyframes relocalized: odometry drift median {np.median(drift):.2f} m (max {drift.max():.2f}); "
              f"known-R error median {np.median(err):.2f} m (max {err.max():.2f}); within 0.5 m: {int((err < 0.5).sum())}, within 1 m: {int((err < 1.0).sum())}")
        pn = [r for r in ok if "err_pnp" in r]
        if pn:
            ep = np.array([r["err_pnp"] for r in pn]); yd = np.array([r["yaw_pnp"] - r["yaw_true"] for r in pn])
            print(f"PnP on {len(pn)}: error median {np.median(ep):.2f} m (max {ep.max():.2f}); its yaw against the truth: median {np.median(np.abs(yd)):.2f}°, max {np.abs(yd).max():.1f}°")
        print(f"median time {np.median([r['s'] for r in ok]):.2f} s per query")
    if a.out:
        import json
        Path(a.out).write_text(json.dumps(rows, indent=0)); print(f"-> {a.out}")


if __name__ == "__main__":
    main()
