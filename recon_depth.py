"""Reconcile DepthAnything across keyframes: one monotone remap of each keyframe's raw output, solved jointly so that
overlapping keyframes agree on where things are.

DepthAnything's depth is only consistent within a frame, and only in order: from one keyframe to the next the same
wall lands 5-15 percent away.  Half of that disagreement is a per-frame miscalibration of the network's output
(measured on kr5: a monotone 8-knot remap of one frame against one neighbour halves the disagreement; a scale and
shift alone does not, the error is not affine).  So each keyframe gets a piecewise-linear, increasing remap of its
raw inverse depth, knots at its own raw quantiles, and all remaps are solved together:

  residual  for every pair of overlapping keyframes, both ways: the log ratio between a frame's depth reprojected into
            its neighbour and the neighbour's own depth at the landing pixel (Huber, 0.15); pixels the neighbour sees
            something much nearer at are occluded, not disagreements, and are dropped
  anchor    the frame's floor pixels (the floor fit's inliers) must lie the camera height below the camera
  prior     the remap stays near the identity where nothing else says otherwise

Solved by sweeps: every keyframe's 8 parameters re-fitted against its neighbours' current state (Jacobi, in
parallel), a few sweeps.  The result is written per keyframe as frames/burst_NNNN/da_recon.npz (knots and values);
plane_model applies it when it loads the raw depth, so everything downstream sees reconciled depth.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

import carto_geom as G
import plane_model as PM

M_KNOTS = 8


def R_cw(yaw, pitch):
    return np.stack([PM.cam_to_world(e, yaw, pitch) for e in np.eye(3)], 1)


class Recon:
    def __init__(self, md, cam_h=1.3172, fov=103.0, width=320, step=5, poses="burst_poses.npy"):
        self.md = Path(md); self.cam_h = cam_h; self.Wo = width
        self.P = np.load(self.md / poses)
        z0 = np.load(self.md / "frames" / "burst_0000" / "depth.npz")["da_raw"]; H0, W0 = z0.shape
        self.Ho = int(round(H0 * width / W0))
        self.K = G.intrinsics(G.focal_from_fov(fov, width), width, self.Ho); self.Ki = np.linalg.inv(self.K)
        masks = G.load_screen_masks(self.md / "masks.npz", (self.Ho, width))
        self.valid = np.ones((self.Ho, width), bool) if masks is None else ~masks["any"]
        self.valid[int(0.68 * self.Ho):int(0.76 * self.Ho), int(0.44 * width):int(0.56 * width)] = False
        vv, uu = np.mgrid[0:self.Ho:step, 0:width:step]
        self.su = uu.reshape(-1); self.sv = vv.reshape(-1)
        self.srays = np.stack([self.su, self.sv, np.ones_like(self.su)], -1).astype(np.float64) @ self.Ki.T
        self.svalid = self.valid[self.sv, self.su]
        self.frames = {}                              # b -> dict(raw, a, b, q, floor (sample mask), Rcw, C)

    # ---- per keyframe data
    def load(self, b):
        if b in self.frames:
            return self.frames[b]
        p = self.md / "frames" / f"burst_{b:04d}" / "depth.npz"
        if not p.exists() or b >= len(self.P):
            return None
        raw = cv2.resize(np.load(p)["da_raw"].astype(np.float32), (self.Wo, self.Ho), interpolation=cv2.INTER_AREA)
        pose = self.P[b]
        fit = G.fit_floor_disparity(raw, self.K, cam_h=self.cam_h, step=4, pitch=float(pose[4]), min_pts=100)
        floor = np.zeros((self.Ho, self.Wo), bool)
        if fit is not None:
            rr, cc = np.asarray(fit["rows"]), np.asarray(fit["cols"]); inl = np.asarray(fit["inlier"], bool)   # all three on the same (rows, cols) grid
            if inl.any():
                floor[np.clip(rr[inl], 0, self.Ho - 1), np.clip(cc[inl], 0, self.Wo - 1)] = True
                floor = cv2.dilate(floor.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        q = np.nanpercentile(raw[self.valid], np.linspace(0.5, 99.5, M_KNOTS))
        if not np.all(np.diff(q) > 1e-6):
            q = np.linspace(np.nanmin(raw), np.nanmax(raw), M_KNOTS)
        d = dict(raw=raw, a=(fit["a"] if fit is not None else np.nan), b=(fit["b"] if fit is not None else np.nan), fit_ok=fit is not None,
                 q=q, floor=floor[self.sv, self.su] & self.svalid, Rcw=R_cw(float(pose[3]), float(pose[4])),
                 C=np.array([pose[0], self.cam_h + pose[1], pose[2]]), params=np.zeros(M_KNOTS))
        self.frames[b] = d
        return d

    def fill_calibration(self):
        """Keyframes without a floor fit take the nearest neighbour's (a, b); the remap does the rest."""
        bs = sorted(self.frames); ok = [b for b in bs if self.frames[b]["fit_ok"]]
        for b in bs:
            if not self.frames[b]["fit_ok"] and ok:
                n = min(ok, key=lambda x: abs(x - b)); self.frames[b]["a"] = self.frames[n]["a"]; self.frames[b]["b"] = self.frames[n]["b"]

    # ---- the remap and the metric depth
    @staticmethod
    def remap_values(q, params):
        steps = np.exp(np.clip(params[1:], -2.0, 2.0))
        return q[0] + params[0] + np.concatenate([[0.0], np.cumsum(steps * np.diff(q))])

    def depth_full(self, d, params=None):
        params = d["params"] if params is None else params
        vals = self.remap_values(d["q"], params)
        raw2 = np.interp(d["raw"], d["q"], vals)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = d["a"] / (raw2 - d["b"])
        z[(z < 0.3) | (z > 80) | ~np.isfinite(z)] = np.nan
        return z.astype(np.float32)

    def depth_samples(self, d, params=None):
        params = d["params"] if params is None else params
        vals = self.remap_values(d["q"], params)
        raw2 = np.interp(d["raw"][self.sv, self.su], d["q"], vals)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = d["a"] / (raw2 - d["b"])
        z[(z < 0.3) | (z > 80) | ~np.isfinite(z)] = np.nan
        return z

    # ---- residuals
    def pair_residual(self, dk, zk_s, dj, zj_full):
        """k's sample points (depth zk_s) reprojected into j, against j's depth there: log ratios (nan where unusable)."""
        Xk = self.srays * zk_s[:, None]; Xw = Xk @ dk["Rcw"].T + dk["C"]; Xj = (Xw - dj["C"]) @ dj["Rcw"]; zp = Xj[:, 2]
        ok = np.isfinite(zp) & (zp > 0.3) & self.svalid
        u = Xj[:, 0] / np.where(ok, zp, 1.0) * self.K[0, 0] + self.K[0, 2]; v = Xj[:, 1] / np.where(ok, zp, 1.0) * self.K[1, 1] + self.K[1, 2]
        ok &= (u >= 0) & (u < self.Wo - 1) & (v >= 0) & (v < self.Ho - 1)
        zs = np.full(len(zp), np.nan)
        if ok.any():
            zs[ok] = cv2.remap(zj_full, u[ok].astype(np.float32).reshape(1, -1), v[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).reshape(-1)
            vj = cv2.remap(self.valid.astype(np.uint8), u[ok].astype(np.float32).reshape(1, -1), v[ok].astype(np.float32).reshape(1, -1), cv2.INTER_NEAREST).reshape(-1) > 0
            zs[ok] = np.where(vj, zs[ok], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.log(zs / zp)
        r[r < math.log(0.7)] = np.nan                                  # j sees something much nearer: k's point is hidden, not wrong
        return r

    def floor_residual(self, d, z_s):
        """height of the floor samples below the camera, against the camera height: log ratio"""
        m = d["floor"] & np.isfinite(z_s)
        if m.sum() < 20:
            return np.zeros(0)
        hy = -((self.srays[m] * z_s[m][:, None]) @ d["Rcw"].T)[:, 1]  # depth below the camera, world up
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(hy / self.cam_h)

    @staticmethod
    def huber(r, delta=0.15):
        a = np.abs(r[np.isfinite(r)])
        return np.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta)).sum(), len(a)

    # ---- the per-keyframe subproblem: refit k's params with every neighbour held
    def refit(self, b, nbrs, w_floor=3.0, w_prior=0.02):
        from scipy.optimize import minimize
        dk = self.frames[b]
        zj_full = {j: self.depth_full(self.frames[j]) for j in nbrs}
        zj_s = {j: self.depth_samples(self.frames[j]) for j in nbrs}
        def cost(p):
            zk_s = self.depth_samples(dk, p); tot = 0.0; n = 0
            for j in nbrs:
                dj = self.frames[j]
                r1 = self.pair_residual(dk, zk_s, dj, zj_full[j]); s1, n1 = self.huber(r1); tot += s1; n += n1
                r2 = self.pair_residual(dj, zj_s[j], dk, self.depth_full(dk, p)); s2, n2 = self.huber(r2); tot += s2; n += n2
            fr = self.floor_residual(dk, zk_s); sf, nf = self.huber(fr, 0.1)
            if n == 0 and nf == 0:
                return 1e3
            return (tot + w_floor * sf) / max(n + nf, 1) + w_prior * float(np.sum(p[1:] ** 2)) + w_prior * (p[0] / max(dk["q"][-1] - dk["q"][0], 1e-3)) ** 2
        c0 = cost(dk["params"])
        res = minimize(cost, dk["params"], method="Powell", options=dict(xtol=1e-3, ftol=1e-5, maxiter=1500))
        return (res.x if res.fun <= c0 else dk["params"]), c0, min(res.fun, c0)


def neighbours(rc: Recon, b, span=6, base_lo=0.4, base_hi=5.0, max_n=6):
    out = []
    for dj in sorted(range(-span, span + 1), key=abs):
        if dj == 0:
            continue
        j = b + dj
        if j not in rc.frames:
            continue
        base = float(np.linalg.norm(rc.frames[j]["C"] - rc.frames[b]["C"]))
        if base_lo <= base <= base_hi:
            out.append(j)
        if len(out) >= max_n:
            break
    return out


def _worker(args):
    b, state = args
    rc = _RC; rc.frames = state                                        # the sweep's snapshot (Jacobi)
    nb = neighbours(rc, b)
    if not nb:
        return b, rc.frames[b]["params"], 0.0, 0.0
    p, c0, c1 = rc.refit(b, nb)
    return b, p, c0, c1


_RC = None


def main():
    import argparse, time, multiprocessing as mp
    ap = argparse.ArgumentParser(description="joint monotone reconciliation of DepthAnything across a map's keyframes")
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--cam-h", type=float, default=1.3172)
    ap.add_argument("--sweeps", type=int, default=4); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--poses", default="burst_poses.npy")
    ap.add_argument("--bursts", default=None, help="a:b range")
    a = ap.parse_args()
    global _RC
    md = Path(a.maps_dir) / a.map; rc = Recon(md, cam_h=a.cam_h, poses=a.poses); _RC = rc
    n_b = len(rc.P); lo, hi = (0, n_b) if a.bursts is None else (int(a.bursts.split(":")[0]), int(a.bursts.split(":")[1]))
    t0 = time.time()
    for b in range(lo, min(hi, n_b)):
        rc.load(b)
    rc.fill_calibration()
    print(f"{len(rc.frames)} keyframes loaded ({sum(1 for d in rc.frames.values() if d['fit_ok'])} with a floor fit), {time.time() - t0:.0f}s", flush=True)
    bs = sorted(rc.frames)
    for sweep in range(a.sweeps):
        t1 = time.time()
        state = {b: dict(rc.frames[b]) for b in bs}
        with mp.get_context("fork").Pool(a.procs) as pool:
            results = pool.map(_worker, [(b, state) for b in bs], chunksize=4)
        c0s = []; c1s = []
        for b, p, c0, c1 in results:
            rc.frames[b]["params"] = np.asarray(p); c0s.append(c0); c1s.append(c1)
        print(f"  sweep {sweep + 1}: mean cost {np.mean(c0s):.4f} -> {np.mean(c1s):.4f} ({time.time() - t1:.0f}s)", flush=True)
    # the measure that matters: pairwise disagreement before and after, over all neighbour pairs
    def disagreement(use_params):
        rs = []
        for b in bs:
            dk = rc.frames[b]; zk = rc.depth_samples(dk, dk["params"] if use_params else np.zeros(M_KNOTS))
            for j in neighbours(rc, b, max_n=3):
                dj = rc.frames[j]; zj = rc.depth_full(dj, dj["params"] if use_params else np.zeros(M_KNOTS))
                r = rc.pair_residual(dk, zk, dj, zj); r = r[np.isfinite(r)]
                if len(r):
                    rs.append(np.median(np.abs(r)))
        rs = np.array(rs); return rs
    r0 = disagreement(False); r1 = disagreement(True)
    print(f"neighbour disagreement, median over pairs of the median |log ratio|: {np.median(r0):.3f} -> {np.median(r1):.3f}  (= {100 * (math.exp(np.median(r0)) - 1):.0f}% -> {100 * (math.exp(np.median(r1)) - 1):.0f}% of depth); p90 {np.percentile(r0, 90):.3f} -> {np.percentile(r1, 90):.3f}")
    for b in bs:
        d = rc.frames[b]
        np.savez(md / "frames" / f"burst_{b:04d}" / "da_recon.npz", q=d["q"].astype(np.float32), v=rc.remap_values(d["q"], d["params"]).astype(np.float32),
                 a=np.float32(d["a"]), b=np.float32(d["b"]), params=d["params"].astype(np.float32))
    print(f"-> da_recon.npz in {len(bs)} keyframe folders; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
