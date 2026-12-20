#!/usr/bin/env python3
"""Fit the keyframe poses to the landmarks: minimise the fit energy (fit_energy.py) by moving
and turning Mei in the history.

Each keyframe k gets a perturbation (dx, dy, dz, dyaw) of its pose (--no-y holds the heights); the
vertical step prior is looser than the horizontal one because the floor odometry cannot see
stairs; its landmarks ride with it rigidly, X = C_k' + R_k'^T x_cam, so the whole view of the keyframe moves as one.  The
objective is

    F = sum over correspondences  rho(|X_k - X_j|)                      the fit energy
      + w_rel * sum over consecutive keyframes  |step'_k - Ry(dyaw_k) step_k|^2 / sp^2
                                             + (dyaw_{k+1} - dyaw_k)^2 / sy^2      the odometry
      + w_abs * sum over keyframes  (|dp_k|^2 / sp^2 + dyaw_k^2 / sy^2)         stay put
      + anchor: keyframe 0 does not move (the gauge)

rho is pseudo-Huber with knee --huber m: quadratic under it, the plain distance above, so
the energy is the sum of distances for everything a pose error explains and a wrong match
cannot pull a keyframe far.  The odometry term says the step from one keyframe to the next,
in the first one's own heading, stays what the odometry measured: a loop error then spreads
along the walk instead of landing on one keyframe.  Gradients are analytic (the rotation's
derivative by a central difference per keyframe), the solver L-BFGS.

  python3 fit_poses.py --map kingsrow3_stream --maps-dir /mnt/d/maps --poses burst_poses_log.npy --truth burst_poses_fixed.npy
  python3 fit_poses.py --map kr4 --maps-dir /mnt/d/maps --out burst_poses_fit.npy

--w-rel 0 --w-abs 0 leaves the energy and the anchor alone, for the question whether the
energy by itself is enough."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carto_geom as G
import relocalize as RL
import stereo_points as SP
import fit_energy as FE


class PoseFit:
    def __init__(self, bank, corr, poses, cam_h, huber=0.5, w_rel=1.0, w_abs=0.0, sp=0.3, sy_deg=0.5, anchor=1e4, fit_y=True, sp_y=1.0):
        self.bank = bank; self.P0 = np.asarray(poses, np.float64).copy(); self.n = len(self.P0); self.cam_h = float(cam_h)
        self.huber = float(huber); self.w_rel = float(w_rel); self.w_abs = float(w_abs); self.sp = float(sp); self.sy = math.radians(sy_deg)
        self.sig = np.array([sp, sp_y, sp])          # the odometry's step is trusted less vertically: stairs do not show in the floor odometry
        self.anchor = float(anchor); self.fit_y = bool(fit_y)
        # landmarks of every keyframe in one array, with their owner
        ks = sorted(bank.kf); off = {}; xs = []; own = []; o = 0
        for k in ks:
            off[k] = o; xc = bank.kf[k]["xc"].astype(np.float64); xs.append(xc); own.append(np.full(len(xc), k)); o += len(xc)
        self.xc = np.concatenate(xs) if xs else np.zeros((0, 3)); self.owner = np.concatenate(own).astype(int) if own else np.zeros(0, int)
        self.a = np.concatenate([off[c["k"]] + np.asarray(c["ik"], int) for c in corr]) if corr else np.zeros(0, int)
        self.b = np.concatenate([off[c["j"]] + np.asarray(c["ij"], int) for c in corr]) if corr else np.zeros(0, int)
        self.ka = self.owner[self.a]; self.kb = self.owner[self.b]
        self.steps = self.P0[1:, [0, 1, 2]] - self.P0[:-1, [0, 1, 2]]                 # odometry steps between consecutive keyframes
        self.R0 = np.stack([SP.rot_world_to_cam(0.0, float(p[4])) for p in self.P0])   # the pitch part; R(yaw, pitch) = R0(pitch) @ Ry(-yaw)
        self.evals = 0

    # -- poses from the parameter vector
    def poses(self, th):
        th = th.reshape(self.n, 4)
        P = self.P0.copy(); P[:, 0] += th[:, 0]; P[:, 1] += th[:, 1]; P[:, 2] += th[:, 2]; P[:, 3] += th[:, 3]
        return P

    def frames(self, P):
        """Camera centres, R (X = C + xc @ R, i.e. R^T applied) and dR/dyaw for every keyframe, vectorised."""
        C = np.c_[P[:, 0], self.cam_h + P[:, 1], P[:, 2]]
        c, s_ = np.cos(-P[:, 3]), np.sin(-P[:, 3]); z = np.zeros(len(P)); o = np.ones(len(P))
        Ry = np.stack([np.stack([c, z, s_], 1), np.stack([z, o, z], 1), np.stack([-s_, z, c], 1)], 1)          # Ry(-yaw)
        dRy = -np.stack([np.stack([-s_, z, c], 1), np.stack([z, z, z], 1), np.stack([-c, z, -s_], 1)], 1)     # d/dyaw of Ry(-yaw)
        return C, np.einsum("nij,njk->nik", self.R0, Ry), np.einsum("nij,njk->nik", self.R0, dRy)

    def energy_terms(self, th, grad=True):
        """Value and gradient of F.  Returns (F, g, info) with info = dict(E=sum of plain distances, d=distances)."""
        P = self.poses(th); C, R, dR = self.frames(P)
        X = C[self.owner] + np.einsum("ni,nij->nj", self.xc, R[self.owner])
        v = X[self.a] - X[self.b]; d = np.linalg.norm(v, axis=1)
        s = np.sqrt(1.0 + (d / self.huber) ** 2)
        F = float((self.huber ** 2 * (s - 1.0)).sum())
        g = np.zeros((self.n, 4))
        if grad and len(d):
            gv = v / s[:, None]                                                   # d rho / d v
            np.add.at(g[:, :3], self.ka, gv); np.add.at(g[:, :3], self.kb, -gv)
            # d X / d yaw = xc @ dR  (per landmark)
            dXa = np.einsum("ni,nij->nj", self.xc[self.a], dR[self.ka]); dXb = np.einsum("ni,nij->nj", self.xc[self.b], dR[self.kb])
            np.add.at(g[:, 3], self.ka, (gv * dXa).sum(1)); np.add.at(g[:, 3], self.kb, -(gv * dXb).sum(1))
        th2 = th.reshape(self.n, 4)
        # the odometry term
        if self.w_rel > 0 and self.n > 1:
            dy = th2[:-1, 3]; c_, s_ = np.cos(dy), np.sin(dy); st = self.steps
            rot = np.c_[c_ * st[:, 0] + s_ * st[:, 2], st[:, 1], -s_ * st[:, 0] + c_ * st[:, 2]]
            r = (th2[1:, :3] - th2[:-1, :3]) + st - rot
            q = th2[1:, 3] - th2[:-1, 3]
            F += self.w_rel * float(((r / self.sig) ** 2).sum() + (q ** 2).sum() / self.sy ** 2)
            if grad:
                gr = 2 * self.w_rel * r / self.sig ** 2
                g[1:, :3] += gr; g[:-1, :3] -= gr
                drot = np.c_[-s_ * st[:, 0] + c_ * st[:, 2], np.zeros(len(st)), -c_ * st[:, 0] - s_ * st[:, 2]]
                g[:-1, 3] += -(gr * drot).sum(1)
                gq = 2 * self.w_rel * q / self.sy ** 2
                g[1:, 3] += gq; g[:-1, 3] -= gq
        if self.w_abs > 0:
            F += self.w_abs * float((th2[:, :3] ** 2).sum() / self.sp ** 2 + (th2[:, 3] ** 2).sum() / self.sy ** 2)
            if grad:
                g[:, :3] += 2 * self.w_abs * th2[:, :3] / self.sp ** 2; g[:, 3] += 2 * self.w_abs * th2[:, 3] / self.sy ** 2
        # the anchor: keyframe 0 stays
        F += self.anchor * float((th2[0] ** 2).sum())
        if grad:
            g[0] += 2 * self.anchor * th2[0]
        if not self.fit_y:
            g[:, 1] = 0.0
        self.evals += 1
        return F, g.ravel(), dict(E=float(d.sum()), d=d)

    def fit(self, maxiter=300, log=print, every=25):
        from scipy.optimize import minimize
        th0 = np.zeros(self.n * 4)
        hist = []; t0 = time.time()
        F0, _, i0 = self.energy_terms(th0, grad=False)
        log(f"  start: F {F0:,.1f}  E {i0['E']:,.1f} m  (mean {i0['d'].mean():.2f} m over {len(i0['d']):,})")

        def fun(th):
            F, g, info = self.energy_terms(th)
            hist.append((time.time() - t0, F, info["E"]))
            return F, g
        it = [0]

        def cb(th):
            it[0] += 1
            if it[0] % every == 0:
                F, _, info = self.energy_terms(th, grad=False)
                log(f"  iter {it[0]:4d}: F {F:,.1f}  E {info['E']:,.1f} m  mean {info['d'].mean():.2f} m  ({time.time() - t0:.1f}s)")
        res = minimize(fun, th0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=maxiter, maxfun=maxiter * 4, ftol=1e-10, gtol=1e-6))
        th = res.x; F, _, info = self.energy_terms(th, grad=False)
        dt = time.time() - t0
        log(f"  done: {it[0]} iterations, {self.evals} evaluations in {dt:.1f}s ({1e3 * dt / max(1, self.evals):.1f} ms each); F {F:,.1f}  E {info['E']:,.1f} m  mean {info['d'].mean():.2f} m  median {np.median(info['d']):.2f} m  ({res.message})")
        return self.poses(th), th.reshape(self.n, 4), info, hist


def write_fitted_path(md, P, Pf, log=print):
    """odometry_fit.json: the per-frame odometry (odometry.json) carried along with its keyframes'
    corrections, interpolated in time between keyframes, so the viewer's path and marker follow
    the fit (position, height and heading); the original stays untouched."""
    import json
    src = md / "odometry.json"
    if not src.exists():
        return
    o = json.loads(src.read_text()); kf = np.asarray(o.get("keyframes", []), int); n = len(o["x"])
    if len(kf) == 0 or len(Pf) < len(kf):
        return
    kf = np.clip(kf[:len(Pf)], 0, n - 1)
    d = np.asarray(Pf, np.float64)[:len(kf), :4] - np.asarray(P, np.float64)[:len(kf), :4]      # dx, dy, dz, dyaw per keyframe
    d[:, 3] = np.angle(np.exp(1j * d[:, 3]))
    idx = np.arange(n)
    corr = np.stack([np.interp(idx, kf, d[:, c]) for c in range(4)], 1)
    for key, c in (("x", 0), ("y", 1), ("z", 2), ("yaw", 3)):
        o[key] = (np.asarray(o[key], np.float64) + corr[:, c]).round(4).tolist()
    o["fitted"] = True
    (md / "odometry_fit.json").write_text(json.dumps(o, indent=0))
    log(f"-> {md / 'odometry_fit.json'} (the frame path carried along with the fit; the viewer prefers it)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--poses", default="burst_poses.npy"); ap.add_argument("--truth", default=None, help="poses to compare with (a bundle-adjusted set)")
    ap.add_argument("--out", default=None, help="write the fitted poses here (in the map folder)")
    ap.add_argument("--corr", default=None, help="correspondences saved by fit_energy.py --save (else they are built here)")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--huber", type=float, default=0.5); ap.add_argument("--w-rel", type=float, default=1.0); ap.add_argument("--w-abs", type=float, default=0.0)
    ap.add_argument("--step-sigma", type=float, default=0.3, help="odometry step uncertainty (m)"); ap.add_argument("--yaw-sigma", type=float, default=0.5, help="per step (deg)")
    ap.add_argument("--no-y", action="store_true", help="hold the heights (default: fitted, with a looser step prior of --step-sigma-y)")
    ap.add_argument("--step-sigma-y", type=float, default=1.0, help="vertical odometry step uncertainty (m): the floor odometry cannot see stairs")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--min-inliers", type=int, default=8); ap.add_argument("--thr", type=float, default=1.5)
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md, 1.32)
    P = np.load(md / a.poses).astype(np.float64)
    bank = RL.LandmarkBank(md, cam_h, a.fov)
    t0 = time.time(); n_land = 0
    for k in range(len(P)):
        n_land += bank.add_keyframe(k, P[k])
    print(f"{a.map}: {len(bank.kf)} keyframes with landmarks, {n_land:,} landmarks ({time.time() - t0:.0f}s)")
    if a.corr:
        z = np.load(a.corr); corr = []; o = 0
        for i, (k, j, n) in enumerate(zip(z["k"], z["j"], z["n"])):
            corr.append(dict(k=int(k), j=int(j), ik=z["ik"][o:o + n], ij=z["ij"][o:o + n], shift=z["shift"][i])); o += n
        print(f"  {len(corr)} keyframe pairs, {o:,} correspondences from {a.corr}")
    else:
        corr, _ = FE.build_correspondences(bank, P, thr=a.thr, min_inl=a.min_inliers)
    fit = PoseFit(bank, corr, P, cam_h, huber=a.huber, w_rel=a.w_rel, w_abs=a.w_abs, sp=a.step_sigma, sy_deg=a.yaw_sigma, fit_y=not a.no_y, sp_y=a.step_sigma_y)
    Pf, th, info, hist = fit.fit(maxiter=a.iters)
    mv = np.hypot(th[:, 0], th[:, 2]); print(f"  pose changes: horizontal median {np.median(mv):.2f} m, max {mv.max():.2f} m (keyframe {int(np.argmax(mv))}); "
                                           f"height max {np.abs(th[:, 1]).max():.2f} m; yaw median {math.degrees(np.median(np.abs(th[:, 3]))):.2f}°, max {math.degrees(np.abs(th[:, 3]).max()):.2f}°")
    s0 = np.diff(P[:, [0, 2]], axis=0); s1 = np.diff(Pf[:, [0, 2]], axis=0); tear = np.linalg.norm(s1 - s0, axis=1)
    print(f"  the walk's steps between consecutive keyframes changed by median {np.median(tear):.2f} m, max {tear.max():.2f} m (between keyframes {int(np.argmax(tear))} and {int(np.argmax(tear)) + 1}; "
          f"a step is {np.median(np.linalg.norm(s0, axis=1)):.2f} m)")
    if a.out:
        np.save(md / a.out, Pf.astype(np.float32)); print(f"-> {md / a.out}")
        write_fitted_path(md, P, Pf)
    FE.report("the fitted poses", bank, corr, Pf, top=4)
    if a.truth:
        T = np.load(md / a.truth).astype(np.float64)
        for lab, Q in (("before", P), ("after", Pf)):
            e = np.hypot(Q[:, 0] - T[:, 0], Q[:, 2] - T[:, 2]); ey = np.abs(Q[:, 1] - T[:, 1]); eyaw = np.degrees(np.abs(RL.wrap(Q[:, 3] - T[:, 3])))
            print(f"  against {a.truth} {lab}: horizontal error median {np.median(e):.2f} m, p90 {np.percentile(e, 90):.2f}, max {e.max():.2f}; height median {np.median(ey):.2f}; yaw median {np.median(eyaw):.2f}°, max {eyaw.max():.2f}°")


if __name__ == "__main__":
    main()
