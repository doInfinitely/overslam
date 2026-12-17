#!/usr/bin/env python3
"""Tight screen masks for a capture, measured from its own footage: the HUD
and Mei's weapon.  Replaces the boxy exclusion rectangles.

  py -3.12 make_masks.py --map kingsrow2          # writes maps/kingsrow2/masks.npz + masks_preview.jpg

HUD: pixels whose colour barely changes across all saved frames (health bar,
portrait, ammo, ability icons, crosshair, top banner).  Over 90-odd frames
from different places the scene has a colour spread above 20 grey levels
everywhere, the HUD below 6, so --hud-std 8 separates them cleanly.  The
"CHANGE HERO" prompt only exists in spawn and is not static, so it is not
caught; it has not been seen to disturb the plane fit.

Weapon: pixels that are persistently NEAR in the DepthAnything maps and are
not floor.  Near alone is not enough: the floor at the bottom edge is only
2 m away and overlaps the weapon's depth range.  Per burst a pixel votes
"weapon" when its raw DA value is above --near (the valley between the far
scene and the near things in the pooled histogram, measured unless given)
and it does not sit on the floor line (carto_geom.fit_floor_disparity gives
the floor's expected raw value on every row; within 15 % of it is floor).
A pixel is weapon when at least --share of the bursts with a floor line say
so; the result is closed, hole-filled, cut down to the pieces touching the
bottom or right edge, and grown by --grow px.  Bursts without a floor line
are skipped.

plane_view.py picks masks.npz up automatically (carto_geom.load_screen_masks).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import carto_geom as G


def hud_mask(jpgs, hud_std, min_blob=200, grow=3, log=print):
    s1 = s2 = None
    for f in jpgs:
        im = cv2.imread(f).astype(np.float64)
        if s1 is None:
            s1 = np.zeros_like(im); s2 = np.zeros_like(im)
        s1 += im; s2 += im * im
    n = len(jpgs)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean * mean, 0)).max(axis=2)
    m = (std < hud_std).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    k, cc, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, k) if st[i, cv2.CC_STAT_AREA] >= min_blob]
    m = np.isin(cc, keep).astype(np.uint8)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    log(f"HUD: colour spread < {hud_std} over {n} frames -> {len(keep)} pieces, {100 * m.mean():.2f}% of the frame")
    return m > 0, std


def near_threshold(raws):
    """Valley of the pooled raw-DA histogram between the far scene (the
    mode below 3) and the near things (the mode above 4)."""
    pool = np.concatenate([r[::8, ::8].ravel() for r in raws])
    pool = pool[np.isfinite(pool)]
    h, e = np.histogram(pool, bins=120, range=(0, max(12.0, float(np.percentile(pool, 99.9)))))
    hs = np.convolve(h, np.ones(5) / 5, mode="same")
    c = 0.5 * (e[1:] + e[:-1])
    lo = int(np.argmax(np.where(c < 3, hs, 0)))
    hi = int(np.argmax(np.where(c > 4, hs, 0)))
    if hi <= lo:
        return 4.5
    return float(c[lo + int(np.argmin(hs[lo:hi]))])


def gun_mask(md, poses, K, cam_h, near, share, floor_tol=0.15, grow=6, min_piece=0.003, log=print):
    H, W = None, None
    votes = None; n_used = 0
    raws = []
    for b in range(len(poses)):
        npz = md / "frames" / f"burst_{b:04d}" / "depth.npz"
        if not npz.exists():
            continue
        raws.append(np.load(npz)["da_raw"].astype(np.float32))
    if not raws:
        raise SystemExit("no depth.npz under frames/ (capture with --save-frames)")
    if near is None:
        near = near_threshold(raws)
    H, W = raws[0].shape
    rows = np.arange(H, dtype=np.float64)[:, None]
    votes = np.zeros((H, W), np.int32)
    for b, raw in enumerate(raws):
        pitch = float(poses[b][4])
        fit = G.fit_floor_disparity(raw, K, cam_h, 8, pitch=pitch)
        if fit is None or fit["frac"] < 0.3:
            continue
        tan_eff = ((rows - K[1, 2]) / K[1, 1]) * math.cos(pitch) - math.sin(pitch)
        raw_floor = np.where(tan_eff > 0.03, (fit["a"] / cam_h) * tan_eff + fit["b"], np.nan)
        on_floor = np.abs(raw / raw_floor - 1.0) < floor_tol
        on_floor &= np.isfinite(raw_floor)
        votes += ((raw > near) & ~on_floor)
        n_used += 1
    if n_used == 0:
        raise SystemExit("no burst has a floor line; cannot separate the weapon from the near floor")
    m = (votes >= math.ceil(share * n_used)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    k, cc, st, _ = cv2.connectedComponentsWithStats(m)
    keep = []
    for i in range(1, k):
        x, y, w, h, a = st[i]
        touches = (y + h >= H - 2) or (x + w >= W - 2)
        if a >= min_piece * H * W and touches and x + w / 2 > 0.4 * W:
            keep.append(i)
    m = np.isin(cc, keep).astype(np.uint8)
    ff = m.copy(); pad = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)
    m = (m | (ff == 0)).astype(np.uint8)
    if grow:
        m = cv2.dilate(m, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    ys, xs = np.nonzero(m)
    log(f"weapon: raw > {near:.2f} and off the floor line in >= {share * 100:.0f}% of {n_used} bursts -> "
        f"{len(keep)} piece{'s' if len(keep) != 1 else ''}, {100 * m.mean():.1f}% of the frame"
        + (f", spans x {xs.min() / W:.2f}..{xs.max() / W:.2f}  y {ys.min() / H:.2f}..{ys.max() / H:.2f}" if len(xs) else ""))
    return m > 0, near, n_used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: the map's calibrated value, else %.2f m)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--hud-std", type=float, default=8.0, help="colour spread (grey levels) below which a pixel is HUD")
    ap.add_argument("--near", type=float, default=None, help="raw DA value above which a pixel is near (default: measured valley)")
    ap.add_argument("--share", type=float, default=0.6, help="share of bursts that must call a pixel weapon")
    ap.add_argument("--grow", type=int, default=6, help="safety margin around the weapon (px)")
    ap.add_argument("--preview-burst", type=int, default=1)
    ap.add_argument("--no-boxes", action="store_true", help="HUD from the colour statistic only, without the fixed widget boxes")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map

    if args.cam_h is None:

        args.cam_h = G.camera_height(md)
    jpgs = sorted(glob.glob(str(md / "frames" / "burst_*" / "f*.jpg")))
    if not jpgs:
        raise SystemExit(f"no frames under {md / 'frames'} (capture with --save-frames)")
    poses = np.load(md / "burst_poses.npy").astype(np.float64)
    probe = cv2.imread(jpgs[0]); H, W = probe.shape[:2]
    K = G.intrinsics(G.focal_from_fov(args.fov, W), W, H)

    hud, std = hud_mask(jpgs, args.hud_std)
    if not args.no_boxes:
        # widgets that animate (ammo ring, ability icons, health bar) can slip
        # through the colour statistic; their screen boxes are fixed, so add them
        for (x0, y0), (x1, y1) in G.FLOOR_EXCLUDE_BOXES[1:] + (((0.00, 0.00), (1.00, 0.06)),):
            hud[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = True
    gun, near, n_used = gun_mask(md, poses, K, args.cam_h, args.near, args.share)
    out = md / "masks.npz"
    np.savez_compressed(out, shape=np.array([H, W]), hud=np.packbits(hud), gun=np.packbits(gun),
                        params=json.dumps(dict(hud_std=args.hud_std, near=near, share=args.share, grow=args.grow,
                                               frames=len(jpgs), bursts_used=n_used, fov=args.fov)))
    # preview on one frame
    cand = sorted(glob.glob(str(md / "frames" / f"burst_{args.preview_burst:04d}" / "f*.jpg"))) or jpgs
    im = cv2.imread(cand[len(cand) // 2])
    o = im.copy()
    o[gun] = (0.45 * o[gun] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    o[hud] = (0.35 * o[hud] + 0.65 * np.array([0, 255, 255])).astype(np.uint8)
    for m, col in ((gun, (255, 0, 255)), (hud, (0, 255, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, col, 2)
    cv2.putText(o, f"magenta: weapon (raw DA > {near:.2f}, off the floor line, {args.share * 100:.0f}% of bursts)   "
                   f"cyan: HUD (colour spread < {args.hud_std:g} over {len(jpgs)} frames)",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
    cv2.putText(o, f"magenta: weapon (raw DA > {near:.2f}, off the floor line, {args.share * 100:.0f}% of bursts)   "
                   f"cyan: HUD (colour spread < {args.hud_std:g} over {len(jpgs)} frames)",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(str(md / "masks_preview.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out} and {md / 'masks_preview.jpg'}  (plane_view.py uses them automatically)")


if __name__ == "__main__":
    main()
