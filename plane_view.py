#!/usr/bin/env python3
"""Planes in one view of a passive capture: find them, fuse them, look at them.

  py -3.12 plane_view.py --map kingsrow2 --burst 1
  py -3.12 plane_view.py --map kingsrow2 --burst 1 --screenshot planes.png   # no window

Takes the DepthAnything map the cartographer saved for a burst
(maps/<map>/frames/burst_NNNN/depth.npz, --save-frames) and the frame it
belongs to, finds the planes in it and overlays them on the grey frame,
each plane in a colour no neighbour shares.  Nothing moves: this is one
view, the few frames after the Ice Wall dropped.

Plane finding is the ramp finder from potemkin_demo (facade.ramps): a plane
is a straight ramp in inverse depth across the picture, q = A·x + B·y + C,
so planes are searched one after another, each the largest connected patch
that fits one ramp, refit and regrown three times.  DepthAnything output is
inverse depth already, so it goes in as it is.  Two changes for game views:
the fit tolerance is a fraction of each pixel's own depth (potemkin used a
fraction of the picture's depth range, far too coarse with a gun 1 m away
and walls 8 m away), and after the coarse search every pixel of the half-
resolution picture is assigned on its own to whichever nearby plane it fits
best, so plane outlines (arches, jambs, crate edges) are drawn at the depth
map's native resolution rather than the search grid's.  Pixels that fit no
plane go to the nearest plane: everything in view belongs to some plane.
The weapon and HUD are left out: tightly, from maps/<map>/masks.npz when
make_masks.py has measured them for this capture, otherwise by the exclusion
boxes (--boxes forces the boxes, --include-hud masks nothing).

Fusion (live): two touching planes become one when a single ramp fitted to
both still fits them, i.e. when at least the required share of each one's
pixels lies within the fusion tolerance of the joint plane.  That is the
detector's own test with a looser tolerance, so it needs no metric scale.
The tolerance is the knob; the share is a guard against a big plane
swallowing a small one that only half fits.

  ← / →        fusion tolerance −/+ 0.5 % of depth   (slider at the bottom, draggable)
  ↑ / ↓        required share of each plane that must fit, +/− 5 %
  [ / ]        fit tolerance ÷/× 1.25 and search again (slow: seconds)
  1 2 3 ...    switch burst (searches again)
  O            outlines on/off      A  overlay strength      D  show depth instead of the frame
  N            number the planes    H  hide/show the text    S  save PNG next to the frames
  hover        plane under the cursor: tilt, distance, area
  Esc          quit

Metric (for the hover read-out only): the DA map is made metric per frame
from its floor line (raw = a/z + b, carto_geom.fit_floor_disparity); without
a floor the global DA scale from calibration.json is used.  DepthAnything is
only roughly affine in inverse depth, so tilt and distance of far planes are
approximate; fusion deliberately does not depend on them.  Planes are in the
camera frame (x right, y down, z forward); tilt is measured against gravity
after undoing the recorded pitch.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carto_geom as G

PALETTE = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
                    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
                    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
                    (170, 110, 40), (128, 0, 0), (170, 255, 195), (128, 128, 0),
                    (255, 215, 180), (0, 0, 128)], np.uint8)


# ----------------------------------------------------------------------------- plane finding
def ramps(q, valid, n_max=40, tol=0.04, min_frac=0.002, iters=250, w=640, seed=0, log=None):
    """Flat surfaces in an inverse-depth map (potemkin_demo facade.ramps, with a
    relative tolerance).  Returns (labels (h, w), [dict(k, p=(A, B, C) in the
    FULL-resolution pixel frame, area)], (h, w))."""
    H, W = q.shape
    h = int(round(w * H / W))
    qs = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA)
    ok = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    ok &= np.isfinite(qs)
    q_lo = float(np.percentile(qs[ok], 2))
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(seed)

    def fits(p):
        pred = p[0] * xx + p[1] * yy + p[2]
        return np.abs(qs - pred) < tol * np.maximum(pred, q_lo)

    free, lab, out = ok.copy(), np.zeros((h, w), np.int32), []
    n_ok = int(ok.sum())
    for k in range(1, n_max + 1):
        ys, xs = np.where(free)
        if len(xs) < min_frac * h * w:
            break
        best = (0, None, None)
        n_it = max(60, int(iters * min(1.0, 2.0 * len(xs) / max(n_ok, 1))))
        for _ in range(n_it):
            i = rng.integers(len(xs))
            cx, cy = xs[i], ys[i]
            near = np.where((np.abs(xs - cx) < 0.12 * w) & (np.abs(ys - cy) < 0.12 * w))[0]
            if len(near) < 30:
                continue
            j = rng.choice(near, 3, replace=False)
            M = np.c_[xs[j], ys[j], np.ones(3)]
            if abs(np.linalg.det(M)) < 30:
                continue
            p = np.linalg.solve(M, qs[ys[j], xs[j]])
            inl = free & fits(p)
            cc = cv2.connectedComponents(inl.astype(np.uint8), connectivity=8)[1]
            if cc[cy, cx] == 0:
                continue
            piece = cc == cc[cy, cx]          # only the patch around the sample: other planes cross this ramp too
            if piece.sum() > best[0]:
                best = (int(piece.sum()), p, piece)
                if best[0] > 0.6 * len(xs):
                    break
        if best[1] is None or best[0] < min_frac * h * w:
            break
        _, p, piece = best
        for _ in range(3):                    # refit on the patch and let it regrow
            p = np.linalg.lstsq(np.c_[xx[piece], yy[piece], np.ones(piece.sum())], qs[piece], rcond=None)[0]
            inl = free & fits(p)
            n, cc, st, _ = cv2.connectedComponentsWithStats(inl.astype(np.uint8), connectivity=8)
            keep = [c for c in range(1, n) if (st[c, cv2.CC_STAT_AREA] >= 0.002 * h * w and (cc == c)[piece].any())
                    or st[c, cv2.CC_STAT_AREA] >= 0.004 * h * w]
            grown = np.isin(cc, keep)
            if not grown.any():
                break
            piece = grown
        free &= ~piece
        if piece.sum() >= min_frac * h * w:
            lab[piece] = k
            out.append(dict(k=k, p=p * [w / W, w / W, 1.0], area=float(piece.mean())))
            if log:
                log(f"  plane {k}: {100 * piece.mean():.1f}% of the view")
    return lab, out, (h, w)


def assign_pixels(q, valid, lab_work, planes, tol, grow=6, cap=2.0):
    """Per-pixel labels at q's resolution.  Each pixel takes, among the planes
    whose coarse patch (grown by `grow` px) covers it, the one whose ramp it
    fits best, when that fit is within cap·tol of its depth; the rest go to
    the nearest labelled pixel's plane.  Returns labels (H, W) int32, 0 =
    outside the valid area."""
    H, W = q.shape
    up = cv2.resize(lab_work, (W, H), interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    q_lo = float(np.percentile(q[valid], 2))
    best_r = np.full((H, W), np.inf, np.float32)
    best = np.zeros((H, W), np.int32)
    kern = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    for pl in planes:
        k = pl["k"]; A, B, C = pl["p"]
        region = cv2.dilate((up == k).astype(np.uint8), kern) > 0
        pred = A * xx + B * yy + C
        r = np.abs(q - pred) / np.maximum(pred, q_lo)
        take = region & (r < best_r)
        best_r[take] = r[take]; best[take] = k
    best[(best_r > cap * tol)] = 0
    best[~valid] = 0
    holes = valid & (best == 0)
    if holes.any() and (best > 0).any():
        dist, near = cv2.distanceTransformWithLabels((best == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(int(near.max()) + 1, np.int32)
        src[near[best > 0]] = best[best > 0]
        filled = src[near]
        best[holes] = filled[holes]
    best[~valid] = 0
    return best


def plane_from_ramp(p, a, b, K):
    """Ramp (A, B, C) on the raw DA map → metric plane n·X = d, camera frame
    (x right, y down, z forward).  raw = a/z + b, and 1/z is linear in the
    pixel: 1/z = (Kᵀ)⁻¹... i.e. m = Kᵀ·p_q = n / d."""
    pq = np.array([p[0] / a, p[1] / a, (p[2] - b) / a], float)
    m = K.T @ pq
    nn = float(np.linalg.norm(m))
    if nn < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 1e9
    n = m / nn
    return n, 1.0 / nn


def refit_ramp(q, mask, n_pts=4000):
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    sel = np.linspace(0, len(xs) - 1, min(n_pts, len(xs))).astype(int)
    xs, ys = xs[sel].astype(float), ys[sel].astype(float)
    return np.linalg.lstsq(np.c_[xs, ys, np.ones(len(xs))], q[ys.astype(int), xs.astype(int)], rcond=None)[0]


# ----------------------------------------------------------------------------- fusion
def boundaries(lab):
    """Pairs of touching labels with their shared border pixels (row, col)."""
    pairs = {}
    for a, b, rows, cols in ((lab[:, :-1], lab[:, 1:], *np.mgrid[0:lab.shape[0], 0:lab.shape[1] - 1]),
                             (lab[:-1, :], lab[1:, :], *np.mgrid[0:lab.shape[0] - 1, 0:lab.shape[1]])):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        key = lo.astype(np.int64) * 100000 + hi
        order = np.argsort(key, kind="stable")
        key_s, rr, cc = key[order], rows[m][order], cols[m][order]
        cuts = np.flatnonzero(np.diff(key_s)) + 1
        for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(key_s)]):
            kk = (int(key_s[s] // 100000), int(key_s[s] % 100000))
            pr, pc = pairs.get(kk, (np.zeros(0, int), np.zeros(0, int)))
            pairs[kk] = (np.r_[pr, rr[s:e]], np.r_[pc, cc[s:e]])
    return pairs


class Fusion:
    """Agglomerative merging of touching planes.  Two groups merge when one
    ramp refitted to their union fits at least `share` of each group's
    sampled pixels within `tol` of their depth.  Per-pixel labels stay as
    they are; fusion is a lookup table on top of them."""

    def __init__(self, q, lab, planes, a, b, K, min_border=15, n_samp=3000):
        self.q, self.lab, self.K = q, lab, K
        self.a, self.b = a, b
        self.ids = [pl["k"] for pl in planes]
        self.p0 = {pl["k"]: np.asarray(pl["p"], float) for pl in planes}
        self.pairs = {kk: v for kk, v in boundaries(lab).items() if len(v[0]) >= min_border}
        self.q_lo = float(np.percentile(q[lab > 0], 2)) if (lab > 0).any() else 1e-3
        self.samples = {}
        for k in self.ids:
            ys, xs = np.nonzero(lab == k)
            sel = np.linspace(0, len(xs) - 1, min(n_samp, len(xs))).astype(int)
            self.samples[k] = (ys[sel].astype(float), xs[sel].astype(float), q[ys[sel], xs[sel]].astype(float))
        self.cache = {}

    def _fit(self, members):
        key = frozenset(members)
        if key not in self.cache:
            ys = np.concatenate([self.samples[k][0] for k in members])
            xs = np.concatenate([self.samples[k][1] for k in members])
            qq = np.concatenate([self.samples[k][2] for k in members])
            p = np.linalg.lstsq(np.c_[xs, ys, np.ones(len(xs))], qq, rcond=None)[0]
            self.cache[key] = p
        return self.cache[key]

    def params(self, members):
        """(ramp, metric normal, metric distance) of a group."""
        p = self._fit(members)
        n, d = plane_from_ramp(p, self.a, self.b, self.K)
        return p, n, d

    def share_fit(self, p, members, tol):
        """Smallest share, over the member planes, of pixels the ramp p fits."""
        worst = 1.0
        for k in members:
            ys, xs, qq = self.samples[k]
            pred = p[0] * xs + p[1] * ys + p[2]
            ok = np.abs(qq - pred) < tol * np.maximum(pred, self.q_lo)
            worst = min(worst, float(ok.mean()))
        return worst

    def run(self, tol, share=0.85):
        groups = {k: {k} for k in self.ids}      # representative -> members
        owner = {k: k for k in self.ids}
        while True:
            best = None
            seen = set()
            for (i, j) in self.pairs:
                gi, gj = owner[i], owner[j]
                if gi == gj or (gi, gj) in seen or (gj, gi) in seen:
                    continue
                seen.add((gi, gj))
                union = groups[gi] | groups[gj]
                p = self._fit(union)
                # each original plane must fit the joint ramp, not just the union on average
                sc = self.share_fit(p, union, tol)
                if sc >= share and (best is None or sc > best[0]):
                    best = (sc, gi, gj)
            if best is None:
                break
            _, gi, gj = best
            groups[gi] |= groups[gj]
            for k in groups[gj]:
                owner[k] = gi
            del groups[gj]
        return groups, owner


def colour_groups(groups, owner, pairs):
    """Greedy graph colouring: neighbours never share a colour."""
    reps = sorted(groups, key=lambda r: -sum(1 for _ in groups[r]))
    adj = {r: set() for r in reps}
    for (i, j) in pairs:
        gi, gj = owner[i], owner[j]
        if gi != gj:
            adj[gi].add(gj); adj[gj].add(gi)
    order = sorted(reps, key=lambda r: -len(adj[r]))
    col = {}
    for r in order:
        used = {col[n] for n in adj[r] if n in col}
        free = [c for c in range(len(PALETTE)) if c not in used]
        if free:
            counts = {c: sum(1 for v in col.values() if v == c) for c in free}
            col[r] = min(free, key=lambda c: (counts[c], c))
        else:
            col[r] = len(col) % len(PALETTE)
    return col


# ----------------------------------------------------------------------------- data
# Screen regions that are not the scene, as fractions of (W, H): Mei's weapon
# (two boxes hugging its outline, tighter than the floor fit's single box so
# the bottom of a doorway beside it still shows), the health/ability HUD, the
# ammo ring under the crosshair, the top banner.
PLANE_EXCLUDE_BOXES = (((0.50, 0.56), (1.00, 1.00)), ((0.78, 0.46), (1.00, 1.00)),
                       ((0.00, 0.82), (0.26, 1.00)), ((0.45, 0.78), (0.54, 0.95)),
                       ((0.00, 0.00), (1.00, 0.06)))


def hud_mask(H, W, boxes=PLANE_EXCLUDE_BOXES):
    m = np.zeros((H, W), bool)
    for (x0, y0), (x1, y1) in boxes:
        m[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = True
    return m


def pick_frame(da, jpgs):
    """The saved DA map comes from one of the burst's frames; take the frame
    whose edges agree with the depth edges best."""
    small = cv2.resize(da, (640, int(640 * da.shape[0] / da.shape[1])), interpolation=cv2.INTER_AREA)
    v = cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    de = cv2.Canny(v, 20, 60) > 0
    best = (-1.0, jpgs[-1])
    for f in jpgs:
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        fe = cv2.dilate(cv2.Canny(g, 60, 160), np.ones((5, 5), np.uint8)) > 0
        s = float((de & fe).sum()) / max(1, de.sum())
        if s > best[0]:
            best = (s, f)
    return best[1], best[0]


class View:
    def __init__(self, md: Path, burst: int, fov: float, res_w: int, include_hud: bool, cam_h: float,
                 boxes: bool = False):
        d = md / "frames" / f"burst_{burst:04d}"
        z = np.load(d / "depth.npz")
        self.burst = burst
        da = G.apply_da_recon(md, burst, z["da_raw"].astype(np.float32))      # reconciled across keyframes when recon_depth.py has run
        pose = z["pose"].astype(float)
        self.pitch = float(pose[4])
        # floor_speed.py measures how far the recorded pitch anchor is off; apply it everywhere
        fsj = md / "floor_speed.json"
        self.pitch_offset = 0.0
        if fsj.exists():
            try:
                self.pitch_offset = float(json.loads(fsj.read_text()).get("pitch_offset_rad", 0.0) or 0.0)
            except Exception:
                self.pitch_offset = 0.0
        self.pitch += self.pitch_offset
        H, W = da.shape
        self.K_full = G.intrinsics(G.focal_from_fov(fov, W), W, H)
        jpgs = sorted(glob.glob(str(d / "f*.jpg")))
        self.frame_path, self.frame_score = (str(d / "f00.jpg"), 1.0) if G.SPLAT_DEPTH else pick_frame(da, jpgs)      # the splat depth was rendered at f00's pose
        frame = cv2.imread(self.frame_path)
        # metric calibration from the floor line
        fit = None if G.SPLAT_DEPTH else G.fit_floor_disparity(da, self.K_full, cam_h, 8, pitch=self.pitch)
        if G.SPLAT_DEPTH:
            self.a, self.b, self.metric = 1.0, 0.0, "splat depth (metric inverse depth)"; self.a0, self.b0 = 1.0, 0.0
        elif fit is not None and fit["frac"] >= 0.3:
            self.a, self.b, self.metric = fit["a"], fit["b"], f"floor line ({fit['frac'] * 100:.0f}% inliers)"
            self.a0, self.b0 = fit["a"], fit["b"]           # the floor line as fitted, before any cap
            # The line's shift b is the raw value of "infinitely far".  Fitted on
            # the floor alone it often lands above the raw values of the far
            # scene, which then comes out behind the camera.  Cap it just under
            # the far end of this frame and refit the scale on the floor inliers.
            far = float(np.percentile(da[np.isfinite(da)], 1.0)) - 0.02
            if self.b > far:
                rr, cc, tan_eff, _, _, _ = G.floor_candidate_grid(H, W, 8, self.K_full, self.pitch)
                inl = fit["inlier"]
                self.b = far
                self.a = float(cam_h * np.median((da[rr[inl], cc[inl]] - far) / np.maximum(tan_eff[inl], 1e-3)))
                self.metric += f", shift capped {fit['b']:.2f}→{far:.2f}"
        else:
            cal = md / "calibration.json"
            self.a, self.b = 1.0, 0.0
            if cal.exists():
                self.a = float(json.loads(cal.read_text()).get("da_scale", 1.0))
            self.metric = "global DA scale (no floor line: angles approximate)"
            self.a0, self.b0 = self.a, self.b
        # working picture: half resolution
        res_h = int(round(res_w * H / W))
        self.res = (res_w, res_h)
        self.q = cv2.resize(da, self.res, interpolation=cv2.INTER_AREA)
        self.valid = np.isfinite(self.q)
        self.mask_src = "nothing masked"
        if not include_hud:
            masks = None if boxes else G.load_screen_masks(md / "masks.npz", (res_h, res_w))
            if masks is not None:
                self.valid &= ~masks["any"]
                self.mask_src = "measured masks (masks.npz)"
            else:
                self.valid &= ~hud_mask(res_h, res_w)
                self.mask_src = "exclusion boxes (run make_masks.py for tight ones)"
        self.K = self.K_full.copy(); self.K[:2] *= res_w / W
        self.gray = cv2.cvtColor(cv2.resize(frame, self.res, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.frame_name = Path(self.frame_path).name
        self.lab = None; self.planes = []; self.fusion = None

    def detect(self, tol, work=640, n_max=40, log=print):
        lab_w, planes, _ = ramps(self.q, self.valid, n_max=n_max, tol=tol, w=work, log=None)
        # ramps were fitted on the half-res picture, so p is in half-res pixels already
        self.lab = assign_pixels(self.q, self.valid, lab_w, planes, tol)
        self.planes = [pl for pl in planes if (self.lab == pl["k"]).any()]
        self.fusion = Fusion(self.q, self.lab, self.planes, self.a, self.b, self.K)
        log(f"burst {self.burst}: {len(self.planes)} planes at tol {tol:.3f} "
            f"({self.frame_name}, edge match {self.frame_score:.2f}; metric from {self.metric})")

    def tilt_text(self, n):
        """Tilt against gravity after undoing the recorded pitch: camera y is
        down, so a floor/ceiling normal is ±y."""
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ny = n[1] * cp - n[2] * sp         # rotate about x by -pitch (y down frame)
        ang = math.degrees(math.acos(min(1.0, abs(ny))))
        if ang < 15:
            return "level (floor/ceiling)"
        if ang > 75:
            return "upright (wall)"
        return f"tilted {ang:.0f}° from level"


# ----------------------------------------------------------------------------- rendering
def render(view: View, groups, owner, colours, alpha, outlines, numbers, show_depth):
    lab = view.lab
    H, W = lab.shape
    if show_depth:
        v = cv2.normalize(np.where(np.isfinite(view.q), view.q, 0), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        base = cv2.applyColorMap(v, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    else:
        base = np.repeat(view.gray[:, :, None], 3, axis=2)
    # label -> group -> colour LUT
    lut = np.zeros((int(lab.max()) + 1, 3), np.uint8)
    for k in view.fusion.ids:
        lut[k] = PALETTE[colours[owner[k]]]
    col = lut[lab]
    glab = np.zeros_like(lab)
    gid = {r: i + 1 for i, r in enumerate(groups)}
    for k in view.fusion.ids:
        glab[lab == k] = gid[owner[k]]
    img = base.astype(np.float32)
    m = lab > 0
    img[m] = img[m] * (1 - alpha) + col[m].astype(np.float32) * alpha
    img[~m] *= 0.55
    if outlines:
        edge = np.zeros((H, W), bool)
        edge[:, 1:] |= (glab[:, 1:] != glab[:, :-1]) & (glab[:, 1:] > 0) & (glab[:, :-1] > 0)
        edge[1:, :] |= (glab[1:, :] != glab[:-1, :]) & (glab[1:, :] > 0) & (glab[:-1, :] > 0)
        img[edge] = img[edge] * 0.25
    img = np.clip(img, 0, 255).astype(np.uint8)
    if numbers:
        for r, i in gid.items():
            ys, xs = np.nonzero(glab == i)
            if len(xs) < 200:
                continue
            cx, cy = int(np.median(xs)), int(np.median(ys))
            cv2.putText(img, str(i), (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(i), (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img, glab, gid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--burst", type=int, default=0, help="burst whose saved frame/depth to use")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: the map's calibrated value, else %.2f m)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--tol", type=float, default=0.04, help="plane fit tolerance as a fraction of depth")
    ap.add_argument("--fuse", type=float, default=0.06,
                    help="fusion tolerance as a fraction of depth (planes merge when one ramp fits both this well)")
    ap.add_argument("--fuse-share", type=float, default=0.85,
                    help="share of each plane's pixels the joint ramp must fit")
    ap.add_argument("--work", type=int, default=640, help="width of the search grid")
    ap.add_argument("--res", type=int, default=1280, help="width of the working/display picture")
    ap.add_argument("--max-planes", type=int, default=40)
    ap.add_argument("--include-hud", action="store_true", help="also fit planes to the weapon and HUD")
    ap.add_argument("--boxes", action="store_true", help="use the exclusion boxes even if masks.npz exists")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--screenshot", default=None, metavar="PNG", help="render once without a window and exit")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map

    if args.cam_h is None:

        args.cam_h = G.camera_height(md)
    bursts = sorted(int(p.name[6:]) for p in (md / "frames").glob("burst_*") if (p / "depth.npz").exists())
    if not bursts:
        raise SystemExit(f"no saved frames under {md / 'frames'} (capture with --save-frames)")
    if args.burst not in bursts:
        raise SystemExit(f"burst {args.burst} has no saved frames; have {bursts}")

    state = dict(burst=args.burst, tol=args.tol, fuse=args.fuse, share=args.fuse_share, alpha=args.alpha,
                 outlines=True, numbers=False, depth=False, hud=True)
    FUSE_MAX = 0.30

    def load(burst):
        v = View(md, burst, args.fov, args.res, args.include_hud, args.cam_h, boxes=args.boxes)
        v.detect(state["tol"], work=args.work, n_max=args.max_planes)
        return v

    view = load(state["burst"])

    def fuse():
        groups, owner = view.fusion.run(state["fuse"], state["share"])
        colours = colour_groups(groups, owner, view.fusion.pairs)
        return groups, owner, colours

    groups, owner, colours = fuse()

    if args.screenshot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    pygame.init()
    W, H = view.res
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"planes · {args.map} burst {state['burst']}")
    font = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()
    SL = pygame.Rect(16, H - 28, 360, 10)          # fusion-angle slider
    dragging = False
    dirty = True
    img = glab = gid = None

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_RIGHT:
                    state["fuse"] = min(FUSE_MAX, state["fuse"] + 0.005); groups, owner, colours = fuse(); dirty = True
                elif ev.key == pygame.K_LEFT:
                    state["fuse"] = max(0.0, state["fuse"] - 0.005); groups, owner, colours = fuse(); dirty = True
                elif ev.key == pygame.K_UP:
                    state["share"] = min(1.0, state["share"] + 0.05); groups, owner, colours = fuse(); dirty = True
                elif ev.key == pygame.K_DOWN:
                    state["share"] = max(0.5, state["share"] - 0.05); groups, owner, colours = fuse(); dirty = True
                elif ev.key in (pygame.K_RIGHTBRACKET, pygame.K_LEFTBRACKET):
                    state["tol"] *= 1.25 if ev.key == pygame.K_RIGHTBRACKET else 0.8
                    view.detect(state["tol"], work=args.work, n_max=args.max_planes)
                    groups, owner, colours = fuse(); dirty = True
                elif pygame.K_1 <= ev.key <= pygame.K_9:
                    b = ev.key - pygame.K_1
                    if b in bursts and b != state["burst"]:
                        state["burst"] = b; view = load(b); groups, owner, colours = fuse(); dirty = True
                        pygame.display.set_caption(f"planes · {args.map} burst {b}")
                elif ev.key == pygame.K_o:
                    state["outlines"] = not state["outlines"]; dirty = True
                elif ev.key == pygame.K_n:
                    state["numbers"] = not state["numbers"]; dirty = True
                elif ev.key == pygame.K_d:
                    state["depth"] = not state["depth"]; dirty = True
                elif ev.key == pygame.K_h:
                    state["hud"] = not state["hud"]
                elif ev.key == pygame.K_a:
                    state["alpha"] = {0.5: 0.7, 0.7: 0.3, 0.3: 0.5}.get(round(state["alpha"], 1), 0.5); dirty = True
                elif ev.key == pygame.K_s:
                    out = md / "frames" / f"planes_b{state['burst']:04d}.png"
                    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); print(f"saved {out}")
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and SL.inflate(0, 16).collidepoint(ev.pos):
                dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            if dragging and ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
                t = float(np.clip((ev.pos[0] - SL.x) / SL.w, 0, 1))
                state["fuse"] = round(t * FUSE_MAX / 0.005) * 0.005
                groups, owner, colours = fuse(); dirty = True

        if dirty:
            img, glab, gid = render(view, groups, owner, colours, state["alpha"], state["outlines"],
                                    state["numbers"], state["depth"])
            dirty = False
        surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        screen.blit(surf, (0, 0))

        if state["hud"]:
            mx, my = pygame.mouse.get_pos()
            hover = ""
            if 0 <= mx < W and 0 <= my < H and glab[my, mx] > 0:
                g = int(glab[my, mx]); rep = [r for r, i in gid.items() if i == g][0]
                p, n, d = view.fusion.params(groups[rep])
                ray = np.linalg.inv(view.K) @ np.array([mx, my, 1.0]); den = float(ray @ n)
                z = d / den if abs(den) > 1e-6 else float("nan")
                area = 100.0 * float((glab == g).mean())
                hover = (f"plane {g}: {view.tilt_text(n)}, {z:.1f} m here, {area:.1f}% of the view, "
                         f"{len(groups[rep])} piece{'s' if len(groups[rep]) != 1 else ''}")
            lines = [f"{args.map} burst {state['burst']} ({view.frame_name})  {len(view.planes)} planes found → "
                     f"{len(groups)} after fusion   metric: {view.metric}   {view.mask_src}",
                     f"fusion tol {state['fuse'] * 100:.1f}% of depth (←/→, slider)   needs {state['share'] * 100:.0f}% of each plane to fit (↑/↓)   "
                     f"fit tol {state['tol'] * 100:.1f}% ([ ] re-search)   bursts {''.join(str(b + 1) for b in bursts if b < 9)}",
                     "O outlines  N numbers  D depth  A strength  H text  S save  Esc quit" + ("   " + hover if hover else "")]
            pad = pygame.Surface((W, 6 + 17 * len(lines)), pygame.SRCALPHA); pad.fill((0, 0, 0, 150))
            screen.blit(pad, (0, 0))
            for i, t in enumerate(lines):
                screen.blit(font.render(t, True, (235, 235, 235)), (8, 4 + i * 17))
            pygame.draw.rect(screen, (40, 40, 40), SL.inflate(4, 4))
            pygame.draw.rect(screen, (120, 120, 130), SL)
            kx = SL.x + int(SL.w * state["fuse"] / FUSE_MAX)
            pygame.draw.rect(screen, (255, 200, 60), pygame.Rect(kx - 4, SL.y - 5, 8, 20))
            screen.blit(font.render(f"fusion tolerance {state['fuse'] * 100:.1f}% of depth  ({len(groups)} planes)",
                                    True, (235, 235, 235)), (SL.right + 12, SL.y - 4))
        pygame.display.flip()
        if args.screenshot:
            pygame.image.save(screen, args.screenshot); print(f"wrote {args.screenshot}")
            running = False
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
