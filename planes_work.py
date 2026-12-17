#!/usr/bin/env python3
"""One keyframe's plane work, shared by live_map.py's local worker and planes_remote.py:
stereo points against the previous keyframes, then plane_model.burst_planes (which writes
the per-keyframe cache entry).  Everything is read from and written to the map directory
layout, so a remote machine only needs a mirror of the files it touches."""
from __future__ import annotations

import os
import math
import time
from pathlib import Path

import cv2
import numpy as np

import carto_geom as G
import plane_model as PM
import stereo_points as SP


def choose_partners(k, poses, n=3, min_base=0.6, max_base=5.0, max_turn=45.0, back=80):
    """Keyframes to triangulate k against: the nearest in sequence, on either side and within
    `back` (80 keyframes, about 100 m of walking), whose camera stands min_base..max_base from k's and is turned less than max_turn.
    The old rule (the previous `span` keyframes) gave a keyframe taken while turning on the
    spot no partner at all - kr7 had stereo for 63% of its keyframes, the offline all-pairs
    run 95% - so its walls came from DepthAnything alone."""
    out = []
    xk, zk, yk = float(poses[k][0]), float(poses[k][2]), float(poses[k][3])
    for dj in range(1, back + 1):
        for j in (k - dj, k + dj):
            if j < 0 or j >= len(poses):
                continue
            base = math.hypot(float(poses[j][0]) - xk, float(poses[j][2]) - zk)
            turn = abs((math.degrees(float(poses[j][3]) - yk) + 180.0) % 360.0 - 180.0)
            if min_base <= base <= max_base and turn <= max_turn:
                out.append(int(j))
                if len(out) >= n:
                    return out
    return out


class KeyframeWorker:
    """Keeps SIFT features of recent keyframes and the plane_model/stereo settings."""

    def __init__(self, md, cam_h, fov=103.0, span=3, cv_threads=None):
        self.md = Path(md); self.cam_h = float(cam_h); self.fov = float(fov); self.span = int(span)
        if cv_threads:
            try:
                cv2.setNumThreads(int(cv_threads))
            except Exception:
                pass
        self.pm_args = PM.default_args(cam_h=self.cam_h, fov=self.fov)
        self.s_args = SP.default_args(cam_h=self.cam_h, fov=self.fov, span=self.span)
        self.sift = cv2.SIFT_create(nfeatures=self.s_args.features); self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.feats = {}; self.K = None; self.Ki = None; self.use_mask = None

    def _features(self, k):
        if k in self.feats:
            return self.feats[k]
        g = cv2.imread(str(self.md / "frames" / f"burst_{k:04d}" / "f00.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        if self.K is None:
            H, W = g.shape
            self.K = G.intrinsics(G.focal_from_fov(self.fov, W), W, H); self.Ki = np.linalg.inv(self.K)
            self.use_mask = (~SP.load_mask(self.md, H, W)).astype(np.uint8) * 255
        kp, des = self.sift.detectAndCompute(g, self.use_mask)
        self.feats[k] = (np.array([p.pt for p in kp], np.float64).reshape(-1, 2), des)
        if len(self.feats) > 60:                      # partners can lie 40 keyframes back (or ahead): keep the nearest
            for old in sorted(self.feats, key=lambda j: -abs(j - k))[:len(self.feats) - 60]:
                self.feats.pop(old, None)
        return self.feats[k]

    def partners(self, k, poses):
        a = self.s_args
        return choose_partners(int(k), poses, n=self.span, min_base=a.min_base, max_base=a.max_base, max_turn=a.max_turn)

    def run(self, k, poses, log=None, partners=None):
        """Stereo + planes for keyframe k (poses: the burst_poses array as written so far;
        partners: the keyframes to triangulate against, default choose_partners).
        Returns dict(n_planes, n_stereo, seconds, stereo_mtime, partners)."""
        t0 = time.time()
        k = int(k)
        fk = self._features(k)
        if fk is None or k >= len(poses):
            raise RuntimeError(f"keyframe {k} not on disk yet")
        partners = [int(j) for j in (partners if partners is not None else self.partners(k, poses)) if 0 <= int(j) < len(poses) and int(j) != k]
        cams = {j: SP.keyframe_cam(poses[j], self.cam_h, self.K) for j in [k] + partners}
        pts = []
        for j in partners:
            fj = self._features(j)
            if fj is None or j not in cams:
                continue
            r = SP.pair_points(cams[j], cams[k], fj, fk, self.K, self.Ki, self.bf, self.s_args)
            if r is not None:
                pts.append(np.c_[r["Xb"], r["xb"], r["par"], r["err"], np.full(len(r["Xb"]), j)])
        sp = self.md / "frames" / f"burst_{k:04d}" / "stereo.npz"
        n_st = 0
        if pts:
            arr = np.concatenate(pts); n_st = len(arr)
            np.savez_compressed(sp, xc=arr[:, :3].astype(np.float32), uv=arr[:, 3:5].astype(np.float32),
                                parallax=arr[:, 5].astype(np.float32), err=arr[:, 6].astype(np.float32), partner=arr[:, 7].astype(np.int32))
        elif sp.exists():
            sp.unlink()
        quiet = log or (lambda s: None)
        try:
            rec = PM.burst_planes(self.md, k, poses[k], self.pm_args, log=quiet)
            n_pl = int(len(rec["planes"])) if rec is not None else 0
        except SystemExit:
            n_pl = 0
        return dict(n_planes=n_pl, n_stereo=int(n_st), seconds=time.time() - t0,
                    stereo_mtime=(sp.stat().st_mtime if sp.exists() else None))


def cache_path(md, k):
    return Path(md) / "planes_cache" / f"burst_{k:04d}.npz"


def stereo_path(md, k):
    return Path(md) / "frames" / f"burst_{k:04d}" / "stereo.npz"


def set_mtime(path, mtime):
    """Give a copied stereo.npz the mtime it had where the cache entry was built, so the
    cache signature (which holds that mtime) still matches."""
    if mtime is not None:
        os.utime(path, (mtime, mtime))
