#!/usr/bin/env python3
"""Bundle adjustment of the keyframe poses from the stereo tracks.

  py -3.12 fit_bundle.py --map kingsrow3_stream --maps-dir D:\\maps

Unknowns: every keyframe's position (x, y, z) and yaw (the pitch stays as
it is: it comes from vertical edges; the camera's height above the floor
under it stays the 1.32 m ruler, y is the height of that floor), and the
3-D position of every track that stereo_points.py linked across keyframes.
Residuals: each observation's reprojection error in pixels; the odometry
step between consecutive keyframes as a soft prior (this is what keeps the
scale: the 5.5 m/s walk); the change of floor height between consecutive
keyframes as a soft prior (--y-sigma of the step: slopes and stairs are
allowed, a jump between frames is not); the yaw track as a soft prior; the
first keyframe pinned.  Huber loss, so a
wrong match costs little.  Solved with scipy's sparse trust-region least
squares; a few thousand tracks take under a minute.

Writes burst_poses_fixed.npy (x, y, z, yaw updated), bundle.json and
pose_bundle.png.  Run stereo_points.py again afterwards (the points move
with the poses), then fit_walk.py --fix-poses for the depth scales, then
plane_model.py.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, lil_matrix

import carto_geom as G
import plane_model as PM

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--px-sigma", type=float, default=1.5, help="pixel noise (px)")
    ap.add_argument("--huber", type=float, default=4.0, help="Huber knee in units of --px-sigma (6 px by default): beyond it a residual counts linearly")
    ap.add_argument("--step-sigma", type=float, default=0.25, help="odometry step prior: fraction of the step plus --step-floor")
    ap.add_argument("--step-floor", type=float, default=0.3, help="metres")
    ap.add_argument("--yaw-sigma", type=float, default=2.0, help="yaw track prior (degrees)")
    ap.add_argument("--y-sigma", type=float, default=0.25, help="floor-height change prior between keyframes: this fraction of the horizontal step plus --y-floor")
    ap.add_argument("--y-floor", type=float, default=0.05, help="metres")
    ap.add_argument("--flat", action="store_true", help="keep every keyframe's floor height as it is (the old 3-parameter fit)")
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--iters", type=int, default=3000, help="function evaluations (a Jacobian costs about 13)")
    ap.add_argument("--from-log", action="store_true", help="start from the odometry path instead of the current fitted poses")
    ap.add_argument("--max-init-err", type=float, default=40.0, help="drop tracks whose starting reprojection error exceeds this (px): wrong links")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-xscale", action="store_true")
    ap.add_argument("--fd", action="store_true", help="finite-difference Jacobian instead of the analytic one (full problem)")
    ap.add_argument("--full", action="store_true", help="solve poses and points together instead of eliminating the points")
    ap.add_argument("--check-jac", action="store_true", help="compare the analytic Jacobian with finite differences and exit")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    if args.cam_h is None:
        args.cam_h = G.camera_height(md)
    if not (md / "burst_poses_log.npy").exists():
        shutil.copy(md / "burst_poses_fixed.npy", md / "burst_poses_log.npy")
    poses_log = np.load(md / "burst_poses_log.npy").astype(np.float64)
    poses_init = poses_log.copy() if args.from_log else np.load(md / "burst_poses_fixed.npy").astype(np.float64)
    tr = np.load(md / "stereo_tracks.npz", allow_pickle=False)
    obs_kf = tr["obs_kf"].astype(int); obs_track = tr["obs_track"].astype(int); obs_uv = tr["obs_uv"].astype(np.float64); xyz0 = tr["track_xyz"].astype(np.float64)
    # keep tracks with enough observations
    cnt = np.bincount(obs_track, minlength=len(xyz0))
    good_tr = cnt >= args.min_obs
    sel = good_tr[obs_track]
    obs_kf, obs_track, obs_uv = obs_kf[sel], obs_track[sel], obs_uv[sel]
    tr_ids, obs_track = np.unique(obs_track, return_inverse=True)
    xyz0 = xyz0[tr_ids]
    kfs = sorted(set(obs_kf.tolist()) | set(range(len(poses_init))))
    kfs = [k for k in kfs if k < len(poses_init)]
    ki = {k: i for i, k in enumerate(kfs)}
    n_k, n_t = len(kfs), len(xyz0)
    f0 = next((md / "frames" / f"burst_{kfs[0]:04d}").glob("*.jpg"))
    import cv2
    H, W = cv2.imread(str(f0)).shape[:2]
    K = G.intrinsics(G.focal_from_fov(args.fov, W), W, H); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pitch = poses_init[:, 4].copy()
    print(f"{n_k} keyframes, {n_t:,} tracks, {len(obs_kf):,} observations; camera {args.cam_h:.2f} m up")

    # start every track from a linear triangulation of all its observations with the starting poses
    def rot_wc(yaw, pt):
        return np.stack([PM.world_to_cam(e, yaw, pt, np.zeros(3)) for e in np.eye(3)], 1)
    Pm = {}
    for k in kfs:
        C = np.array([poses_init[k, 0], args.cam_h + poses_init[k, 1], poses_init[k, 2]]); R = rot_wc(float(poses_init[k, 3]), float(pitch[k]))
        Pm[k] = K @ np.hstack([R, -R @ C[:, None]])
    order = np.argsort(obs_track, kind="stable"); bounds = np.searchsorted(obs_track[order], np.arange(n_t + 1))
    n_retri = 0
    for t in range(n_t):
        idx = order[bounds[t]:bounds[t + 1]]
        if len(idx) < 2:
            continue
        A_ = []
        for i in idx:
            Pk = Pm[obs_kf[i]]; u_, v_ = obs_uv[i]
            A_.append(u_ * Pk[2] - Pk[0]); A_.append(v_ * Pk[2] - Pk[1])
        _, _, vt = np.linalg.svd(np.array(A_))
        Xh = vt[-1]
        if abs(Xh[3]) > 1e-9:
            Xn = Xh[:3] / Xh[3]
            if np.isfinite(Xn).all() and np.linalg.norm(Xn - np.array([poses_init[obs_kf[idx[0]], 0], args.cam_h + poses_init[obs_kf[idx[0]], 1], poses_init[obs_kf[idx[0]], 2]])) < 60:
                xyz0[t] = Xn; n_retri += 1
    print(f"{n_retri:,} tracks re-triangulated from all their observations")
    # drop tracks that still do not fit the starting poses (wrong links) or sit behind a camera
    err0 = np.zeros(len(obs_kf)); behind0 = np.zeros(len(obs_kf), bool)
    for k in kfs:
        m = obs_kf == k
        if not m.any():
            continue
        C = np.array([poses_init[k, 0], args.cam_h + poses_init[k, 1], poses_init[k, 2]])
        Xc = PM.world_to_cam(xyz0[obs_track[m]], float(poses_init[k, 3]), float(pitch[k]), C)
        behind0[m] = Xc[:, 2] <= 0.3
        z = np.maximum(Xc[:, 2], 0.3)
        err0[m] = np.hypot(Xc[:, 0] / z * fx + cx - obs_uv[m, 0], Xc[:, 1] / z * fy + cy - obs_uv[m, 1])
    bad_t = np.zeros(n_t, bool)
    np.maximum.at(bad_t, obs_track, (err0 > args.max_init_err) | behind0)
    keep = ~bad_t[obs_track]
    obs_kf, obs_uv = obs_kf[keep], obs_uv[keep]
    tr_ids2, obs_track = np.unique(obs_track[keep], return_inverse=True)
    xyz0 = xyz0[tr_ids2]; n_t = len(xyz0)
    print(f"dropped {int(bad_t.sum())} tracks that do not fit the starting poses; {n_t:,} tracks, {len(obs_kf):,} observations remain")

    # parameter vector: [x, y, z, yaw] per keyframe (y = floor height under the camera), then xyz per track
    NP = 4
    x0 = np.zeros(NP * n_k + 3 * n_t)
    for k in kfs:
        x0[NP * ki[k]:NP * ki[k] + NP] = [poses_init[k, 0], poses_init[k, 1], poses_init[k, 2], poses_init[k, 3]]
    x0[NP * n_k:] = xyz0.ravel()
    obs_ki = np.array([ki[k] for k in obs_kf])
    steps = [(ki[a], ki[b], poses_log[b, [0, 2]] - poses_log[a, [0, 2]]) for a, b in zip(kfs[:-1], kfs[1:])]
    step_sig = np.array([args.step_sigma * np.linalg.norm(s) + args.step_floor for _, _, s in steps])
    # floor height may change along a step (slope, stairs) but not jump; --flat pins it
    y_sig = np.array([(1e-3 if args.flat else args.y_sigma * np.linalg.norm(s) + args.y_floor) for _, _, s in steps])
    y_init = np.array([poses_init[k, 1] for k in kfs])
    yaw0 = np.array([poses_init[k, 3] for k in kfs]); yaw_sig = math.radians(args.yaw_sigma)
    pitch_k = np.array([pitch[k] for k in kfs])

    def residuals(p):
        P = p[:NP * n_k].reshape(n_k, NP); X = p[NP * n_k:].reshape(n_t, 3)
        out = np.empty(2 * len(obs_kf) + 3 * len(steps) + n_k + NP)
        # reprojection, keyframe by keyframe
        Xo = X[obs_track]
        u = np.empty(len(obs_kf)); v = np.empty(len(obs_kf)); behind_all = np.zeros(len(obs_kf), bool)
        for i in range(n_k):
            m = obs_ki == i
            if not m.any():
                continue
            C = np.array([P[i, 0], args.cam_h + P[i, 1], P[i, 2]])
            Xc = PM.world_to_cam(Xo[m], float(P[i, 3]), float(pitch_k[i]), C)
            z = np.where(Xc[:, 2] > 0.2, Xc[:, 2], 0.2)
            u[m] = Xc[:, 0] / z * fx + cx; v[m] = Xc[:, 1] / z * fy + cy
            behind_all[m] = (Xc[:, 2] <= 0.3) | (Xc[:, 2] > 80.0)
        ru = (u - obs_uv[:, 0]) / args.px_sigma; rv = (v - obs_uv[:, 1]) / args.px_sigma
        # a wrong match may not drag a pose: each observation's pull is bounded at the
        # Huber knee (Cauchy-like weight), and a point behind its camera counts nothing.
        # scipy's loss would also soften the priors, which must stay quadratic.
        e = np.hypot(ru, rv)
        w = 1.0 / np.sqrt(1.0 + (e / args.huber) ** 2)
        w[behind_all] = 0.0
        out[0:2 * len(obs_kf):2] = ru * w
        out[1:2 * len(obs_kf):2] = rv * w
        o = 2 * len(obs_kf)
        for j, (a, b, s) in enumerate(steps):
            d = P[b, [0, 2]] - P[a, [0, 2]] - s
            out[o + 3 * j] = d[0] / step_sig[j]; out[o + 3 * j + 1] = d[1] / step_sig[j]
            out[o + 3 * j + 2] = (P[b, 1] - P[a, 1] - (y_init[b] - y_init[a])) / y_sig[j]
        o += 3 * len(steps)
        dy = (P[:, 3] - yaw0 + math.pi) % (2 * math.pi) - math.pi
        out[o:o + n_k] = dy / yaw_sig
        o += n_k
        out[o:o + NP] = (P[0] - x0[:NP]) / 1e-2                   # gauge: the first keyframe stays put
        return out

    n_obs = len(obs_kf)
    n_res = 2 * n_obs + 3 * len(steps) + n_k + NP

    def jacobian(p):
        """Exact Jacobian as a sparse matrix (reprojection rows: pose x, z, yaw and point x, y, z)."""
        P = p[:NP * n_k].reshape(n_k, NP); X = p[NP * n_k:].reshape(n_t, 3)
        Xo = X[obs_track]
        cxk = P[obs_ki, 0]; cyk = args.cam_h + P[obs_ki, 1]; czk = P[obs_ki, 2]; psi = P[obs_ki, 3]; th = pitch_k[obs_ki]
        dx = Xo[:, 0] - cxk; dy = Xo[:, 1] - cyk; dz = Xo[:, 2] - czk
        cps, sps, cth, sth = np.cos(psi), np.sin(psi), np.cos(th), np.sin(th)
        a = dx * cps - dz * sps; c = dx * sps + dz * cps
        xc = a; yc = -(dy * cth - c * sth); zc = dy * sth + c * cth
        zc = np.where(zc > 0.2, zc, 0.2)
        # d(xc,yc,zc)/d(dx,dy,dz)
        dxc = np.stack([cps, np.zeros_like(cps), -sps], 1)
        dyc = np.stack([sth * sps, -cth, sth * cps], 1)
        dzc = np.stack([cth * sps, sth, cth * cps], 1)
        # d/d(psi)
        dxc_p = -c; dyc_p = sth * a; dzc_p = cth * a
        inv = 1.0 / zc
        def du(dxc_, dzc_): return fx * (dxc_ * inv - xc * dzc_ * inv * inv) / args.px_sigma
        def dv(dyc_, dzc_): return fy * (dyc_ * inv - yc * dzc_ * inv * inv) / args.px_sigma
        rows = []; cols = []; vals = []
        r_u = 2 * np.arange(n_obs); r_v = r_u + 1
        # point columns
        for cidx in range(3):
            rows += [r_u, r_v]; cols += [NP * n_k + 3 * obs_track + cidx] * 2
            vals += [du(dxc[:, cidx], dzc[:, cidx]), dv(dyc[:, cidx], dzc[:, cidx])]
        # pose x, y, z (= -d/d(dx, dy, dz)), yaw
        for cidx in range(3):
            rows += [r_u, r_v]; cols += [NP * obs_ki + cidx] * 2; vals += [-du(dxc[:, cidx], dzc[:, cidx]), -dv(dyc[:, cidx], dzc[:, cidx])]
        rows += [r_u, r_v]; cols += [NP * obs_ki + 3] * 2; vals += [du(dxc_p, dzc_p), dv(dyc_p, dzc_p)]
        o = 2 * n_obs
        for j, (a_, b_, _) in enumerate(steps):
            for ridx, cidx in enumerate((0, 2)):
                rows.append(np.array([o + 3 * j + ridx, o + 3 * j + ridx])); cols.append(np.array([NP * a_ + cidx, NP * b_ + cidx]))
                vals.append(np.array([-1.0, 1.0]) / step_sig[j])
            rows.append(np.array([o + 3 * j + 2, o + 3 * j + 2])); cols.append(np.array([NP * a_ + 1, NP * b_ + 1]))
            vals.append(np.array([-1.0, 1.0]) / y_sig[j])
        o += 3 * len(steps)
        rows.append(o + np.arange(n_k)); cols.append(NP * np.arange(n_k) + 3); vals.append(np.full(n_k, 1.0 / yaw_sig))
        o += n_k
        rows.append(o + np.arange(NP)); cols.append(np.arange(NP)); vals.append(np.full(NP, 1.0 / 1e-2))
        J = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_res, len(p)))
        return J.tocsr()

    if args.check_jac:
        J = jacobian(x0).toarray()
        for name, col in [("pose30 x", NP * 30), ("pose30 y", NP * 30 + 1), ("pose30 z", NP * 30 + 2), ("pose30 yaw", NP * 30 + 3), ("point 100 x", NP * n_k + 300), ("point 100 z", NP * n_k + 302)]:
            h = 1e-6; xp = x0.copy(); xp[col] += h
            fd = (residuals(xp) - residuals(x0)) / h
            nz = np.nonzero(np.abs(J[:, col]) + np.abs(fd) > 1e-6)[0]
            print(f"{name}: {len(nz)} nonzero rows, max |analytic - fd| {np.abs(J[nz, col] - fd[nz]).max():.3e}, max |fd| {np.abs(fd[nz]).max():.3e}")
        return

    # sparsity of the Jacobian (used only with --fd)
    A = lil_matrix((n_res, len(x0)), dtype=int)
    rows = np.arange(len(obs_kf))
    for c in range(NP):
        A[2 * rows, NP * obs_ki + c] = 1; A[2 * rows + 1, NP * obs_ki + c] = 1
    for c in range(3):
        A[2 * rows, NP * n_k + 3 * obs_track + c] = 1; A[2 * rows + 1, NP * n_k + 3 * obs_track + c] = 1
    o = 2 * len(obs_kf)
    for j, (a, b, _) in enumerate(steps):
        for r_ in range(3):
            for c in range(NP):
                A[o + 3 * j + r_, NP * a + c] = 1; A[o + 3 * j + r_, NP * b + c] = 1
    o += 3 * len(steps)
    for i in range(n_k):
        A[o + i, NP * i + 3] = 1
    o += n_k
    for c in range(NP):
        A[o + c, c] = 1

    # --- default: points eliminated.  For given poses each track's best position is its
    # triangulation, so only the 3 pose numbers per keyframe remain: Gauss-Newton on 273
    # unknowns converges in a few iterations where the joint problem crawls.
    order = np.argsort(obs_track, kind="stable"); bounds = np.searchsorted(obs_track[order], np.arange(n_t + 1))
    by_n = {}
    for t in range(n_t):
        idx = order[bounds[t]:bounds[t + 1]]
        by_n.setdefault(len(idx), []).append((t, idx))
    groups = [(n_, np.array([t for t, _ in lst]), np.stack([idx for _, idx in lst])) for n_, lst in by_n.items() if n_ >= 2]

    def triangulate_all(Pp):
        Xall = np.zeros((n_t, 3))
        Pmats = np.zeros((n_k, 3, 4))
        for i in range(n_k):
            C = np.array([Pp[i, 0], args.cam_h + Pp[i, 1], Pp[i, 2]])
            R = np.stack([PM.world_to_cam(e, float(Pp[i, 3]), float(pitch_k[i]), np.zeros(3)) for e in np.eye(3)], 1)
            Pmats[i] = K @ np.hstack([R, -R @ C[:, None]])
        for n_, ts, idxs in groups:
            Pk = Pmats[obs_ki[idxs]]                                   # (T, n, 3, 4)
            u_ = obs_uv[idxs, 0][..., None]; v_ = obs_uv[idxs, 1][..., None]
            A_ = np.concatenate([u_ * Pk[:, :, 2] - Pk[:, :, 0], v_ * Pk[:, :, 2] - Pk[:, :, 1]], 1)   # (T, 2n, 4)
            _, _, vt = np.linalg.svd(A_)
            Xh = vt[:, -1]
            w = np.where(np.abs(Xh[:, 3]) > 1e-12, Xh[:, 3], 1e-12)
            Xall[ts] = Xh[:, :3] / w[:, None]
        return Xall

    def raw_errors(full):
        """plain reprojection errors (px, N x 2) of a full parameter vector"""
        P = full[:NP * n_k].reshape(n_k, NP); X = full[NP * n_k:].reshape(n_t, 3); Xo = X[obs_track]
        out = np.zeros((len(obs_kf), 2))
        for i in range(n_k):
            m = obs_ki == i
            if not m.any():
                continue
            C = np.array([P[i, 0], args.cam_h + P[i, 1], P[i, 2]])
            Xc = PM.world_to_cam(Xo[m], float(P[i, 3]), float(pitch_k[i]), C)
            z = np.where(Xc[:, 2] > 0.2, Xc[:, 2], 0.2)
            out[m, 0] = Xc[:, 0] / z * fx + cx - obs_uv[m, 0]; out[m, 1] = Xc[:, 1] / z * fy + cy - obs_uv[m, 1]
        return out

    def residuals_vp(q):
        Pp = q.reshape(n_k, NP)
        X = triangulate_all(Pp)
        full = np.concatenate([q, X.ravel()])
        return residuals(full)

    def sparsity_vp():
        # a keyframe's pose moves its own observations and, through the triangulation, every observation of the tracks it sees
        S = lil_matrix((n_res, NP * n_k), dtype=int)
        tracks_of_kf = {}
        for i_, t_ in zip(obs_ki, obs_track):
            tracks_of_kf.setdefault(int(i_), set()).add(int(t_))
        obs_by_track = {}
        for o_, t_ in enumerate(obs_track):
            obs_by_track.setdefault(int(t_), []).append(o_)
        for i_, ts in tracks_of_kf.items():
            rows_ = np.array(sorted({o_ for t_ in ts for o_ in obs_by_track[t_]}))
            for c in range(NP):
                S[2 * rows_, NP * i_ + c] = 1; S[2 * rows_ + 1, NP * i_ + c] = 1
        o = 2 * n_obs
        for j, (a_, b_, _) in enumerate(steps):
            for r_ in range(3):
                for c in range(NP):
                    S[o + 3 * j + r_, NP * a_ + c] = 1; S[o + 3 * j + r_, NP * b_ + c] = 1
        o += 3 * len(steps)
        for i_ in range(n_k):
            S[o + i_, NP * i_ + 3] = 1
        o += n_k
        for c in range(NP):
            S[o + c, c] = 1
        return S

    if not args.full:
        q0 = x0[:NP * n_k].copy()
        r0 = raw_errors(np.concatenate([q0, triangulate_all(q0.reshape(n_k, NP)).ravel()])); e0 = np.linalg.norm(r0, axis=1)
        print(f"before: reprojection rms {np.sqrt(np.mean(e0 ** 2)):.2f} px, median {np.median(e0):.2f} px, {np.mean(e0 < 3) * 100:.0f}% within 3 px (points re-triangulated)")
        t0 = time.time()
        res = least_squares(residuals_vp, q0, jac_sparsity=sparsity_vp(), loss="linear", method="trf", tr_solver="lsmr",
                            max_nfev=args.iters, x_scale=(1.0 if args.no_xscale else "jac"), verbose=(2 if args.verbose else 0), ftol=1e-8, xtol=1e-8)
        Pfin = res.x.reshape(n_k, NP)
        Xfin = triangulate_all(Pfin)
        res.x = np.concatenate([res.x, Xfin.ravel()])
        r1 = raw_errors(res.x); rep1 = r1; e1 = np.linalg.norm(rep1, axis=1)
        print(f"after:  reprojection rms {np.sqrt(np.mean(e1 ** 2)):.2f} px, median {np.median(e1):.2f} px, {np.mean(e1 < 3) * 100:.0f}% within 3 px  "
              f"({res.nfev} evaluations, {time.time() - t0:.0f}s, {res.message})")
    else:
        rep0 = raw_errors(x0)
        e0 = np.linalg.norm(rep0, axis=1)
        print(f"before: reprojection rms {np.sqrt(np.mean(e0 ** 2)):.2f} px, median {np.median(e0):.2f} px, {np.mean(e0 < 3) * 100:.0f}% within 3 px")
        t0 = time.time()
    if args.full and args.fd:
        res = least_squares(residuals, x0, jac_sparsity=A, loss="linear", method="trf", tr_solver="lsmr",
                            max_nfev=args.iters, x_scale=(1.0 if args.no_xscale else "jac"), verbose=(2 if args.verbose else 0), ftol=1e-8, xtol=1e-8)
    elif args.full:
        res = least_squares(residuals, x0, jac=jacobian, loss="linear", method="trf", tr_solver="lsmr",
                            max_nfev=args.iters, x_scale=(1.0 if args.no_xscale else "jac"), verbose=(2 if args.verbose else 0), ftol=1e-8, xtol=1e-8)
    if args.full:
        rep1 = raw_errors(res.x)
        e1 = np.linalg.norm(rep1, axis=1)
        print(f"after:  reprojection rms {np.sqrt(np.mean(e1 ** 2)):.2f} px, median {np.median(e1):.2f} px, {np.mean(e1 < 3) * 100:.0f}% within 3 px  "
              f"({res.nfev} evaluations, {time.time() - t0:.0f}s, {res.message})")
    P = res.x[:NP * n_k].reshape(n_k, NP)
    fixed = poses_init.copy()
    for k in kfs:
        fixed[k, 0] = P[ki[k], 0]; fixed[k, 1] = P[ki[k], 1]; fixed[k, 2] = P[ki[k], 2]; fixed[k, 3] = P[ki[k], 3]
    Pxz = P[:, [0, 2]]
    dyaw = np.degrees((P[:, 3] - yaw0 + math.pi) % (2 * math.pi) - math.pi)
    dpos = np.linalg.norm(Pxz - np.array([[poses_init[k, 0], poses_init[k, 2]] for k in kfs]), axis=1)
    dlog = np.linalg.norm(Pxz - np.array([[poses_log[k, 0], poses_log[k, 2]] for k in kfs]), axis=1)
    st_new = np.linalg.norm(np.diff(Pxz, axis=0), axis=1); st_log = np.array([np.linalg.norm(s) for _, _, s in steps])
    print(f"yaw corrections: median |{np.median(np.abs(dyaw)):.2f}| deg, max {np.abs(dyaw).max():.2f} deg; "
          f"positions moved {np.median(dpos):.2f} m median, {dpos.max():.2f} m max from the start; {np.median(dlog):.2f} m median from the odometry path; "
          f"steps vs odometry: ratio median {np.median(st_new / np.maximum(st_log, 1e-6)):.3f}, path {st_new.sum():.1f} m vs {st_log.sum():.1f} m")
    yk = P[:, 1]; dyk = np.diff(yk); grade = dyk / np.maximum(st_new, 0.3)
    print(f"floor height under the camera: {yk.min():+.2f}..{yk.max():+.2f} m (start 0); biggest change between keyframes {dyk[np.argmax(np.abs(dyk))]:+.2f} m "
          f"at keyframe {kfs[int(np.argmax(np.abs(dyk))) + 1]}; steepest grade {100 * grade[np.argmax(np.abs(grade))]:+.0f}%; "
          f"height moved {np.median(np.abs(yk - y_init)):.2f} m median from the start")
    np.save(md / "burst_poses_fixed.npy", fixed.astype(np.float32))
    X = res.x[NP * n_k:].reshape(n_t, 3)
    np.savez_compressed(md / "bundle_points.npz", xyz=X.astype(np.float32), err=e1.astype(np.float32), obs_kf=obs_kf.astype(np.int32), obs_track=obs_track.astype(np.int32),
                        obs_uv=obs_uv.astype(np.float32), resid=rep1.astype(np.float32))
    (md / "bundle.json").write_text(json.dumps(dict(keyframes=n_k, tracks=n_t, observations=int(len(obs_kf)), rms_before=float(np.sqrt(np.mean(e0 ** 2))),
                                                   rms_after=float(np.sqrt(np.mean(e1 ** 2))), yaw_abs_median_deg=float(np.median(np.abs(dyaw))),
                                                   yaw_max_deg=float(np.abs(dyaw).max()), moved_median_m=float(np.median(dpos)),
                                                   y_min=float(yk.min()), y_max=float(yk.max()), y=[round(float(v), 3) for v in yk]), indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (ax, ay) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw=dict(height_ratios=[4, 1]), facecolor="#181820"); ax.set_facecolor("#181820"); ay.set_facecolor("#181820")
    ay.plot(np.concatenate([[0], np.cumsum(st_new)]), yk, "-o", color="#ffb030", ms=3)
    ay.set_xlabel("metres along the path", color="#9a9aa6"); ay.set_ylabel("floor height (m)", color="#9a9aa6"); ay.tick_params(colors="#9a9aa6")
    ax.plot(poses_log[:, 0], poses_log[:, 2], "-o", color="#9a9aa6", ms=3, label="odometry")
    ax.plot(poses_init[:, 0], poses_init[:, 2], "-", color="#60a0ff", lw=1, label="before")
    ax.plot(fixed[:, 0], fixed[:, 2], "-o", color="#ffb030", ms=4, label="bundle")
    ok = e1 < 3
    ax.scatter(X[np.unique(obs_track[ok]), 0], X[np.unique(obs_track[ok]), 2], s=1, c="#e6e6ea", alpha=0.3)
    ax.set_aspect("equal"); ax.legend(frameon=False, labelcolor="#e6e6ea", fontsize=8); ax.tick_params(colors="#9a9aa6")
    ax.set_title(f"{args.map}: bundle-adjusted path and the {int(ok.sum()):,} well-fitted points", color="#e6e6ea", fontsize=10)
    plt.savefig(md / "pose_bundle.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"-> {md / 'burst_poses_fixed.npy'}, {md / 'bundle_points.npz'}, {md / 'pose_bundle.png'}")


if __name__ == "__main__":
    main()
