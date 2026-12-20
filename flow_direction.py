"""The direction of a step from dense optical flow, without depth.

With the rotation between two frames known (the mouse), the earlier frame is warped to the
current orientation and the flow between the two is a pure translation field: every flow
vector lies on the line through its pixel and the epipole, whatever the depth.  So the epipole
is found by voting over the whole textured frame (RANSAC over pairs of flow lines, then a
Gauss-Newton refine of the direction with robust weights), and the epipole's ray, turned into
the world through the camera rotation, is the unit direction of the step.  Its y over its
horizontal length is the slope the walker is on.  The sense of travel (toward or away from
the epipole) comes from whether the flow expands or contracts about it.

Measured against the simulator's truth (6 fps, 0.9 m per frame): slopes within 0.02 of the
truth on textured scenes, including 0.25 m curbs; on a flat-shaded staircase the flow itself
fails and the quality numbers (inlier share, median residual) say so.
"""
from __future__ import annotations

import math
import numpy as np
import cv2


class FlowDirection:
    def __init__(self, K, valid, tau=1.5, max_pts=5000, hypotheses=120, seed=0):
        self.K = np.asarray(K, np.float64); self.Ki = np.linalg.inv(self.K); self.valid = valid.astype(bool)
        self.tau = float(tau); self.max_pts = int(max_pts); self.hyp = int(hypotheses)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        H, W = valid.shape
        self.vv, self.uu = np.mgrid[0:H, 0:W].astype(np.float32)
        self.inner = (self.uu > 8) & (self.uu < W - 9) & (self.vv > 8) & (self.vv < H - 9)
        self.full = np.full((H, W), 255, np.uint8)
        self.valid8 = self.valid.astype(np.uint8)
        self.rng = np.random.default_rng(seed)

    # ---- residuals: the component of each flow vector across its epipolar line, in pixels
    def _resid(self, e, x, y, fx, fy):
        """e: homogeneous epipole(s) (..., 3) = K t.  Returns |f x dir^| with dir the epipolar direction at (x, y)."""
        e = np.asarray(e, np.float64)
        dx = e[..., 0:1] - e[..., 2:3] * x; dy = e[..., 1:2] - e[..., 2:3] * y
        nrm = np.sqrt(dx * dx + dy * dy) + 1e-9
        return np.abs(fx * dy - fy * dx) / nrm, (fx * dx + fy * dy) / nrm

    def solve(self, gS, gT, R_S, R_T):
        """gS, gT: 8-bit gray frames at the mask's size; R_S, R_T: world-to-camera rotations.
        Returns None or dict(t = world unit direction of travel, slope = t_y / |t_h|, n = flow points used,
        inl = inlier share, d_med = median residual in px, e = epipole (x, y) or None when at infinity)."""
        H, W = gT.shape
        Hrot = self.K @ (R_T @ R_S.T) @ self.Ki                       # S pixels -> where T's orientation puts them, same position
        gS2 = cv2.warpPerspective(gS, Hrot, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cover = cv2.warpPerspective(self.full, Hrot, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        f = self.dis.calc(gS2, gT, None); b = self.dis.calc(gT, gS2, None)
        px = self.uu + f[..., 0]; py = self.vv + f[..., 1]
        bx = cv2.remap(b[..., 0], px, py, cv2.INTER_LINEAR); by = cv2.remap(b[..., 1], px, py, cv2.INTER_LINEAR)
        fb = np.hypot(f[..., 0] + bx, f[..., 1] + by)
        mag = np.hypot(f[..., 0], f[..., 1])
        ok = self.valid & cover & self.inner & (fb < 1.0 + 0.1 * mag) & (mag > 0.5)
        ok &= cv2.remap(self.valid8, px, py, cv2.INTER_NEAREST) > 0
        n_all = int(ok.sum())
        if n_all < 2000:
            return None
        x = self.uu[ok].astype(np.float64); y = self.vv[ok].astype(np.float64)
        fx = f[..., 0][ok].astype(np.float64); fy = f[..., 1][ok].astype(np.float64); m = mag[ok].astype(np.float64)
        if len(x) > self.max_pts:
            sel = self.rng.choice(len(x), self.max_pts, replace=False); x, y, fx, fy, m = x[sel], y[sel], fx[sel], fy[sel], m[sel]
        w = np.minimum(m, 15.0) / 15.0                                   # parallax weight, capped so the nearest things do not own the answer
        tau = self.tau + 0.05 * m                                        # a pixel and a half, plus 5% of the flow
        # lines through each flow vector: (fy, -fx, -(fy x - fx y)); two of them meet in a candidate epipole
        L = np.c_[fy, -fx, -(fy * x - fx * y)]
        n = len(x); hyp = min(self.hyp, n // 2)
        i = self.rng.choice(n, hyp, replace=False); j = self.rng.choice(n, hyp, replace=False)
        E = np.cross(L[i], L[j])                                         # (hyp, 3)
        good = np.linalg.norm(E, axis=1) > 1e-6
        if good.sum() < 5:
            return None
        E = E[good]
        r, _ = self._resid(E, x[None, :], y[None, :], fx[None, :], fy[None, :])      # (hyp, n)
        assert r.shape == (len(E), n)
        score = ((r < tau[None, :]) * w[None, :]).sum(axis=1)
        e = E[int(np.argmax(score))]
        t = self.Ki @ e; t /= np.linalg.norm(t)                          # the epipole's ray in the camera: the direction of travel up to sign
        # Gauss-Newton on the two degrees of freedom of t, with Cauchy weights on the residual
        for _ in range(5):
            u = np.cross(t, [0.0, 1.0, 0.0]); u /= max(np.linalg.norm(u), 1e-9)
            if np.linalg.norm(u) < 1e-6:
                u = np.cross(t, [1.0, 0.0, 0.0]); u /= np.linalg.norm(u)
            v = np.cross(t, u)
            def res(a, c):
                tt = t + a * u + c * v; tt = tt / np.linalg.norm(tt)
                return self._resid(self.K @ tt, x, y, fx, fy)[0]
            r0 = res(0.0, 0.0); d = 1e-3
            J = np.c_[(res(d, 0.0) - r0) / d, (res(0.0, d) - r0) / d]
            W = w / (1.0 + (r0 / tau) ** 2)
            A = (J * W[:, None]).T @ J; g = (J * W[:, None]).T @ r0
            try:
                step = -np.linalg.solve(A + 1e-9 * np.eye(2), g)
            except np.linalg.LinAlgError:
                break
            step = np.clip(step, -0.2, 0.2)
            t = t + step[0] * u + step[1] * v; t /= np.linalg.norm(t)
            if np.linalg.norm(step) < 1e-5:
                break
        e = self.K @ t
        r, along = self._resid(e, x, y, fx, fy)
        inl = r < tau
        if inl.sum() < 500:
            return None
        # sense of travel: the earlier position of a point lies toward the epipole (K t) from its current one, so the flow
        # (earlier -> current) runs against the epipolar direction when t is the direction of travel
        if float((w[inl] * along[inl]).sum()) > 0:
            t = -t; e = -e
        t_w = R_T.T @ t
        th = math.hypot(t_w[0], t_w[2])
        if th < 0.6:                                                     # steeper than 53 degrees: a lift, a fall or a wrong answer, not a walk
            return None
        e_px = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
        return dict(t=t_w, slope=float(t_w[1] / max(th, 1e-6)), n=n_all, inl=float(inl.mean()), d_med=float(np.median(r)), e=e_px)
