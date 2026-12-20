#!/usr/bin/env python3
"""Frame-to-frame camera steps from the floor.

Between two frames a short time apart the floor is a known plane (camera
height, per-frame pitch and yaw), so for a candidate step the homography
that maps frame 1 onto frame 0 over the floor is exact.  The step that
makes the warped frame agree with frame 0 is the motion.

Agreement is judged per tile, not over the whole floor region at once:
crates, walls and the weapon stand inside the rows that are "floor" by
geometry and would drag a global correlation toward smaller steps (upright
things move less than the floor at the same row) or toward no motion at
all (the weapon never moves with the world).  Each tile is normalised on
its own and the score is the mean of the best half of the tiles, so the
floor tiles that agree at the right step carry it and the rest cannot.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def rot_cam_to_world(yaw, pitch):
    """World-from-camera rotation (x east, y up, z north; camera x right, y down, z forward)."""
    cy, sy = math.cos(yaw), math.sin(yaw); cp, sp = math.cos(pitch), math.sin(pitch)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
    flip = np.diag([1.0, -1.0, 1.0])
    return R_yaw @ R_pitch @ flip


class Odometer:
    def __init__(self, K, cam_h, valid, near=1.2, far=9.0, tile=24, blur=1.0, hp_sigma=3.0, min_tiles=6, max_band_tiles=7):
        self.K = K; self.Ki = np.linalg.inv(K); self.cam_h = cam_h
        self.valid = valid; self.near = near; self.far = far
        self.max_band = int(max_band_tiles) * int(tile)      # looking down, the floor fills the frame: score only the nearest rows (the cost is per row)
        self.tile = tile; self.blur = blur; self.hp_sigma = hp_sigma; self.min_tiles = min_tiles
        H, W = valid.shape
        self.H, self.W = H, W
        self.vv = np.arange(H)[:, None]

    @staticmethod
    def widen_mask(masked, grow):
        """Grow a screen mask by `grow` px (the weapon bobs while walking)."""
        if grow <= 0:
            return masked
        k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        return cv2.dilate(masked.astype(np.uint8), k) > 0

    def filt(self, gray):
        g = gray.astype(np.float32)
        if self.blur > 0:
            g = cv2.GaussianBlur(g, (0, 0), self.blur)
        return g - cv2.GaussianBlur(g, (0, 0), self.hp_sigma)

    def floor_rows(self, pitch, tilt=0.0):
        """Rows that see the floor between near and far; tilt = the floor's slope along the
        view (radians, uphill ahead positive), which moves the floor's horizon."""
        f = self.K[1, 1]; cy = self.K[1, 2]
        cp, sp = math.cos(pitch - tilt), math.sin(pitch - tilt)
        tan_eff = ((self.vv - cy) / f) * cp - sp
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(tan_eff > 1e-3, self.cam_h / tan_eff, np.nan)
        return np.isfinite(z) & (z > self.near) & (z < self.far)

    def _tiles(self, a, b, w):
        """Per-tile NCC between a and b under weights w (all (H,W) float32)."""
        T = self.tile; H, W = a.shape
        Hc, Wc = (H // T) * T, (W // T) * T
        def s(x):
            return x[:Hc, :Wc].reshape(Hc // T, T, Wc // T, T).sum(axis=(1, 3))
        n = s(w)
        Sa = s(w * a); Sb = s(w * b); Saa = s(w * a * a); Sbb = s(w * b * b); Sab = s(w * a * b)
        with np.errstate(divide="ignore", invalid="ignore"):
            va = Saa - Sa * Sa / n; vb = Sbb - Sb * Sb / n
            ncc = (Sab - Sa * Sb / n) / np.sqrt(va * vb)
        ok = (n >= 0.6 * T * T) & np.isfinite(ncc) & (va / np.maximum(n, 1) > 1.0)
        return ncc, ok

    def _consensus(self, ncc, ok):
        v = ncc[ok]
        if len(v) < self.min_tiles:
            return np.nan
        v = np.sort(v)[::-1]
        return float(np.clip(v[:max(self.min_tiles, len(v) // 2)], -1, 1).mean())

    def pair(self, g0, g1, yaw0, pitch0, yaw1, pitch1, tilt=0.0, hp=None):
        """Everything that does not depend on the candidate step.  tilt: slope of the floor
        along the view direction (radians, uphill ahead positive); the floor plane leans by
        it, the camera stands cam_h*cos(tilt) off it, and a forward step runs up it.
        hp: the two filtered frames when the caller already has them (they do not depend on
        the tilt).  Only the band of rows that holds floor is scored: frame 1 is warped into
        that band alone, which is a third of the frame or less."""
        hp0, hp1 = hp if hp is not None else (self.filt(g0), self.filt(g1))
        floor = self.valid & self.floor_rows(pitch0, tilt)
        rows = np.flatnonzero(floor.any(axis=1))
        if len(rows):
            r0 = int(rows[0]); r1 = min(self.H, r0 + ((int(rows[-1]) + 1 - r0 + self.tile - 1) // self.tile) * self.tile)
            if r1 - r0 > self.max_band:
                r0 = r1 - self.max_band
        else:
            r0 = r1 = 0
        R0 = rot_cam_to_world(yaw0, pitch0); R1 = rot_cam_to_world(yaw1, pitch1)
        cp, sp = math.cos(pitch0), math.sin(pitch0)
        # floor normal in the y-down camera frame: level (0, cos p, -sin p), leaning back by tilt
        ct, stt = math.cos(tilt), math.sin(tilt)
        n_lvl = np.array([0.0, ct, -stt])                      # level frame (x right, y up, z fwd), pointing up, leaning
        M = np.array([[1.0, 0.0, 0.0], [0.0, -cp, sp], [0.0, sp, cp]])   # camera -> level
        n0 = -(M.T @ n_lvl)
        fwd_h = np.array([math.sin(yaw0), 0.0, math.cos(yaw0)])
        fwd = np.array([fwd_h[0] * ct, stt, fwd_h[2] * ct])
        band = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(r0)], [0.0, 0.0, 1.0]])     # band row -> frame row
        return dict(hp0=hp0[r0:r1], hp1=hp1, w0=floor[r0:r1].astype(np.float32), floor=floor, r0=r0, r1=r1, band=band,
                    Rrel=R1.T @ R0, R1=R1, n0=n0, h=self.cam_h * ct, tilt=tilt,
                    fwd=fwd, right=np.array([math.cos(yaw0), 0.0, -math.sin(yaw0)]))

    def score(self, P, s_f, s_l):
        if P["r1"] <= P["r0"]:
            return np.nan
        dc = P["R1"].T @ (s_f * P["fwd"] + s_l * P["right"])
        Hm = self.K @ (P["Rrel"] - np.outer(dc, P["n0"]) / P.get("h", self.cam_h)) @ self.Ki
        warped = cv2.warpPerspective(P["hp1"], Hm @ P["band"], (self.W, P["r1"] - P["r0"]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        w = P["w0"] * np.isfinite(warped)
        ncc, ok = self._tiles(P["hp0"], np.nan_to_num(warped), w)
        return self._consensus(ncc, ok)

    def tilt_test(self, g0, g1, yaw0, pitch0, yaw1, pitch1, s_f, s_l, tilts=(-0.35, -0.26, -0.17, -0.09, 0.0, 0.09, 0.17, 0.26, 0.35)):
        """Consensus of a known step under each floor tilt: (best tilt, its score, the level score).
        A real slope beats the level floor by a margin; on a flat floor the level wins."""
        best = (0.0, -np.inf); level = np.nan
        hp = (self.filt(g0), self.filt(g1))
        for t in tilts:
            P = self.pair(g0, g1, yaw0, pitch0, yaw1, pitch1, tilt=t, hp=hp)
            if P["floor"].sum() < 4 * self.tile * self.tile:
                continue
            sc = self.score(P, s_f, s_l)
            if t == 0.0:
                level = sc
            if np.isfinite(sc) and sc > best[1]:
                best = (t, float(sc))
        return best[0], best[1], level

    def step(self, g0, g1, yaw0, pitch0, yaw1, pitch1, fwd_range=(-0.3, 1.8), lat_range=(0.0, 0.0), coarse=0.06, fine=0.01, tilt=0.0):
        """Best (forward, lateral) step in metres, its consensus score, the
        score at zero motion, and the profile over the coarse forward grid."""
        P = self.pair(g0, g1, yaw0, pitch0, yaw1, pitch1, tilt=tilt)
        if P["floor"].sum() < 4 * self.tile * self.tile:
            return None
        fs = np.arange(fwd_range[0], fwd_range[1] + 1e-9, coarse)
        ls = np.arange(lat_range[0], lat_range[1] + 1e-9, coarse) if lat_range[1] > lat_range[0] else np.array([0.0])
        prof = np.full((len(fs), len(ls)), np.nan)
        for i, sf in enumerate(fs):
            for j, sl in enumerate(ls):
                prof[i, j] = self.score(P, sf, sl)
        if not np.isfinite(prof).any():
            return None
        i, j = np.unravel_index(np.nanargmax(prof), prof.shape)
        best = (float(prof[i, j]), float(fs[i]), float(ls[j]))
        for sf in np.arange(fs[i] - coarse, fs[i] + coarse + 1e-9, fine):
            for sl in (np.arange(ls[j] - coarse, ls[j] + coarse + 1e-9, 2 * fine) if len(ls) > 1 else [0.0]):
                sc = self.score(P, sf, sl)
                if np.isfinite(sc) and sc > best[0]:
                    best = (sc, float(sf), float(sl))
        zero = self.score(P, 0.0, 0.0)
        return dict(fwd=best[1], lat=best[2], score=best[0], zero=float(zero) if np.isfinite(zero) else np.nan,
                    grid=fs, profile=np.nanmax(prof, axis=1), n_tiles=int(np.isfinite(prof).any() and P["floor"].sum() // (self.tile ** 2)))


MOVE_KEYS = ("W", "A", "S", "D")


def integrate_keys(keys, i, st, t0, t1):
    """Walk the move-key events (t_ns, name, down) from index i, with st the key state at t0
    (updated in place), through [t0, t1].  Returns (hold seconds per key, F, L, T, i): F and L
    are the seconds walked along forward and right with the game's normalised diagonal - W
    with D moves at the walking speed along the diagonal, not at sqrt(2) times it - and T the
    seconds the keys asked for any motion (W with S cancel).  i is the first event after t1."""
    tot = {k: 0.0 for k in MOVE_KEYS}; acc = [0.0, 0.0, 0.0]
    t = t0

    def add(d):
        if d <= 0:
            return
        for k, v in st.items():
            if v:
                tot[k] += d
        f = (1 if st["W"] else 0) - (1 if st["S"] else 0); l = (1 if st["D"] else 0) - (1 if st["A"] else 0)
        if f or l:
            n = math.hypot(f, l); acc[0] += d * f / n; acc[1] += d * l / n; acc[2] += d

    while i < len(keys) and keys[i][0] <= t1:
        add((keys[i][0] - t) * 1e-9); t = keys[i][0]; st[keys[i][1]] = keys[i][2]; i += 1
    add((t1 - t) * 1e-9)
    return tot, acc[0], acc[1], acc[2], i


def desktop_frames(paths, strip=0.025, same=8.0, min_bright=140.0, uniform=0.6):
    """Indices of the frames at the end of a stream that show the Windows
    desktop instead of the game (the terminal brought to the front to stop
    the capture).  The taskbar along the bottom is the signature: a light,
    mostly uniform strip that is pixel-identical from frame to frame, where
    the game's bottom rows change as the camera moves."""
    strips = []
    for p in paths:
        f = cv2.imread(str(p))
        if f is None:
            strips.append(None); continue
        H = f.shape[0]
        strips.append(f[int((1 - strip) * H):, :].astype(np.float32))
    if not strips or strips[-1] is None:
        return []
    ref = strips[-1]
    cols = ref.mean(axis=0)                                   # (W, 3) colour along x
    med = np.median(cols, axis=0)
    looks_like_taskbar = med.mean() > min_bright and (np.abs(cols - med).sum(axis=1) < 60).mean() > uniform
    if not looks_like_taskbar:
        return []
    out = []
    for i in range(len(strips) - 1, -1, -1):
        s_ = strips[i]
        if s_ is None or s_.shape != ref.shape or np.abs(s_ - ref).mean() > same:
            break
        out.append(i)
    return sorted(out)
