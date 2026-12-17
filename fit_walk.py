#!/usr/bin/env python3
"""Fit the walked path and each burst's depth scale to the walls.

  py -3.12 fit_walk.py --map kingsrow2          # refines burst_poses_fixed.npy, writes burst_scales.npy

Unknowns: the position of every burst after the first, and one depth
scale per burst (DepthAnything's metric scale drifts from burst to burst).
Everything that ties them together is linear in those unknowns, so it is
one weighted least-squares problem, Huber-reweighted and re-matched a few
times like ICP:

  log steps        p_b − p_a = step from the input log           (prior)
  wall matches     n·(p_b − p_a) = s_a·d_a − s_b·d_b              (a wall seen from both)
                   with s fixed at 1 for walls placed from their floor contact
  scale hints      s_b = (contact distance / DA distance)         (inside one burst)
  smoothness       s_b − s_a = 0,  and weakly  s_b = 1

A wall match is one equation: the wall's distance from camera a, minus
its distance from camera b, must equal how far the camera moved along the
wall's normal between a and b.  When two keyframes both place the same
facade from its floor contact and still disagree by 1.5 m, no depth scale
is involved and only the cameras can be wrong, so that pair moves the
path.  The matches come from plane_model.match_walls, the same test the
merge uses to decide that two placements are one wall (parallel,
overlapping footprints, within --reach along the normal), run after the
closer-view veto with the current poses and scales, so the fit sees exactly
the pairs the merge would otherwise have to reconcile.  plane_model.py
then applies the scales to the depth-placed planes and the poses to
everything.

Writes burst_poses_fixed.npy, burst_scales.npy, walk_fit.json, pose_fit.png;
keeps the log-only path as burst_poses_log.npy.
"""
from __future__ import annotations

import argparse
import time
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

import carto_geom as G

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import plane_model as PM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--span", type=int, default=3, help="match walls between keyframes at most this far apart in sequence")
    ap.add_argument("--match-deg", type=float, default=12.0)
    ap.add_argument("--reach", type=float, default=2.5, help="two overlapping parallel walls at most this far apart are the same wall (m)")
    ap.add_argument("--overlap", type=float, default=0.2, help="fraction of one wall's points that must land on the other's footprint")
    ap.add_argument("--min-area", type=float, default=1.5); ap.add_argument("--max-depth", type=float, default=12.0)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--min-pair", type=int, default=2, help="matches a pair of bursts needs before they count")
    ap.add_argument("--prior-sigma", type=float, default=0.35)
    ap.add_argument("--no-scales", action="store_true", help="keep every burst's depth scale at 1")
    ap.add_argument("--no-veto", action="store_true", help="match without the closer-view veto")
    ap.add_argument("--fix-poses", action="store_true", help="keep the positions in burst_poses_fixed.npy (after fit_bundle.py) and solve only the depth scales")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: the map's calibrated value, else %.2f m)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--plane-tol", type=float, default=0.04); ap.add_argument("--fuse", type=float, default=0.08)
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    if args.cam_h is None:
        args.cam_h = G.camera_height(md)
    src = md / "burst_poses_fixed.npy"
    if not src.exists():
        raise SystemExit("run fix_poses.py first (burst_poses_fixed.npy missing)")
    if not (md / "burst_poses_log.npy").exists():
        shutil.copy(src, md / "burst_poses_log.npy")
    poses0 = np.load(md / "burst_poses_log.npy").astype(np.float64)
    if args.fix_poses:
        # the bundle adjustment's poses are the truth here: yaws and positions from it, the log only for the step prior
        bundled = np.load(src).astype(np.float64)
        poses0[:, 3] = bundled[:, 3]
        poses0[:, 1] = bundled[:, 1]                     # the floor heights it fitted stay too
    n = len(poses0)
    # plane_model's own defaults, so the cache signature is the one plane_model.py writes
    pm_args = PM.default_args(tol=args.plane_tol, fuse=args.fuse, fov=args.fov, cam_h=args.cam_h)
    # camera-frame geometry of every burst (built or read from plane_model's cache)
    recs_cam = {}
    hints = {}
    misses = [b for b in range(n) if (md / "frames" / f"burst_{b:04d}" / "depth.npz").exists() and not PM.cache_hit(md, b, pm_args)]
    if misses:
        print(f"planes cache: {len(misses)} of {n} keyframes are not built for these settings; building them now "
              f"(about 40 s each, ~{len(misses) * 40 / 60:.0f} min) - plane_model.py would do the same", flush=True)
    t_build = time.time(); n_built = 0
    for b in range(n):
        miss = b in misses
        try:
            rec = PM.burst_planes(md, b, poses0[b], pm_args, log=print if miss else (lambda s: None))
        except SystemExit:
            rec = None
        if miss:
            n_built += 1
            print(f"  built {n_built}/{len(misses)}  ({time.time() - t_build:.0f}s)", flush=True)
        if rec is None:
            continue
        z = np.load(md / "planes_cache" / f"burst_{b:04d}.npz", allow_pickle=False)
        recs_cam[b] = {k: z[k] for k in z.files if k != "sig"}
        for pl in recs_cam[b]["planes_cam"]:
            if len(pl) > 6 and int(pl[5]) == 2 and np.isfinite(pl[6]) and 0.3 < pl[6] < 3.0:
                hints.setdefault(b, []).append((float(pl[6]), float(pl[3])))
    bursts = sorted(recs_cam)
    if len(bursts) < 2:
        raise SystemExit("fewer than two bursts with planes")
    K_work, hw = PM.working_intrinsics(md, bursts[0], pm_args)
    print("depth-scale hints from contact walls: " + ", ".join(
        f"b{b}:{np.average([h for h, a in hs], weights=[a for h, a in hs]):.2f}" for b, hs in sorted(hints.items())))

    p = poses0[:, [0, 2]].copy()
    if args.fix_poses:
        p = bundled[:, [0, 2]].copy()
    s = np.ones(n)
    ip = {b: k for k, b in enumerate(bursts[1:])}        # position unknown index
    n_p = 2 * len(ip)
    isc = {b: n_p + k for k, b in enumerate(bursts)}      # scale unknown index
    n_unk = n_p + len(bursts)

    def eff(m, side):
        """a wall's distance from its camera as currently believed (scaled if depth-placed)."""
        d, q, b = m["d" + side], m["q" + side], m[side]
        return d if q >= 2 else s[b] * d

    matches = []
    res = np.zeros(0)
    for it in range(args.iters):
        poses_it = poses0.copy(); poses_it[:, 0] = p[:, 0]; poses_it[:, 2] = p[:, 1]
        per = [PM.to_world(recs_cam[b], poses_it[b], pm_args, float(s[b])) for b in bursts]
        cams = {int(pb["burst"]): pb["cam"] for pb in per}
        if not args.no_veto:
            per = PM.closer_view_veto(per, K_work, hw, pm_args.block, pm_args, log=lambda s_: None)
        wrecs, pairs = PM.match_walls(per, span=args.span, deg=args.match_deg, reach=args.reach,
                                      overlap=args.overlap, same_side=True)
        matches = []
        for pr in pairs:
            wa, wb = wrecs[pr["ia"]], wrecs[pr["ib"]]
            if wa["b"] > wb["b"]:
                wa, wb = wb, wa
            if wa["area"] < args.min_area or wb["area"] < args.min_area:
                continue
            # distance from each camera, unscaled (to_world scaled depth-placed planes by s)
            da = float(wa["n"] @ (wa["c"] - cams[wa["b"]])); db = float(wb["n"] @ (wb["c"] - cams[wb["b"]]))
            if wa["quality"] < 2: da /= max(s[wa["b"]], 1e-6)
            if wb["quality"] < 2: db /= max(s[wb["b"]], 1e-6)
            if da > args.max_depth or db > args.max_depth or da <= 0 or db <= 0:
                continue
            nm = wa["n"] + wb["n"]; nm = np.array([nm[0], nm[2]]); nm /= max(np.linalg.norm(nm), 1e-9)
            matches.append(dict(a=wa["b"], b=wb["b"], n=nm, da=da, db=db, qa=wa["quality"], qb=wb["quality"],
                                off=pr["off"], area=min(wa["area"], wb["area"])))
        # a lone match between two bursts cannot be checked against anything: drop it
        per_pair = {}
        for m in matches:
            per_pair[(m["a"], m["b"])] = per_pair.get((m["a"], m["b"]), 0) + 1
        matches = [m for m in matches if per_pair[(m["a"], m["b"])] >= args.min_pair]
        rows, rhs, wts = [], [], []

        def add(coefs, value, w):
            row = np.zeros(n_unk)
            for col, c in coefs:
                row[col] += c
            rows.append(row); rhs.append(value); wts.append(w)
        for a, b in zip(bursts[:-1], bursts[1:]):
            step = poses0[b, [0, 2]] - poses0[a, [0, 2]]
            sig = args.prior_sigma * np.linalg.norm(step) + 0.5
            for k in range(2):
                coefs = []
                if b in ip: coefs.append((2 * ip[b] + k, 1.0))
                if a in ip: coefs.append((2 * ip[a] + k, -1.0))
                add(coefs, step[k], 1.0 / sig)
            add([(isc[b], 1.0), (isc[a], -1.0)], 0.0, 1.0 / 0.25)          # scale smoothness
        for b in bursts:
            add([(isc[b], 1.0)], 1.0, 1.0 / 0.6)                            # weak pull to 1
            for h, area in hints.get(b, []):
                r_ = s[b] - h; sig = 0.15 * h
                hub = 1.0 if abs(r_) < 2 * sig else 2 * sig / abs(r_)
                add([(isc[b], 1.0)], h, math.sqrt(hub) * min(area, 20.0) / 5.0 / sig)
        for m in matches:
            a, b = m["a"], m["b"]
            r_ = float(m["n"] @ (p[b] - p[a])) - (eff(m, "a") - eff(m, "b"))
            sig = 0.3 + 0.08 * abs(eff(m, "a"))
            hub = 1.0 if abs(r_) < 2 * sig else 2 * sig / abs(r_)
            coefs = []; value = 0.0
            for k in range(2):
                if b in ip: coefs.append((2 * ip[b] + k, m["n"][k]))
                if a in ip: coefs.append((2 * ip[a] + k, -m["n"][k]))
            if m["qa"] >= 2: value += m["da"]
            else: coefs.append((isc[a], -m["da"]))
            if m["qb"] >= 2: value -= m["db"]
            else: coefs.append((isc[b], m["db"]))
            add(coefs, value, math.sqrt(hub) / sig)
        if args.no_scales:
            for b in bursts:
                add([(isc[b], 1.0)], 1.0, 1e3)
        if args.fix_poses:
            for b, k in ip.items():
                for c in range(2):
                    add([(2 * k + c, 1.0)], bundled[b, [0, 2]][c], 1e3)
        A = np.array(rows) * np.array(wts)[:, None]; y = np.array(rhs) * np.array(wts)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        for b, k in ip.items():
            p[b] = sol[2 * k:2 * k + 2]
        for b in bursts:
            s[b] = float(np.clip(sol[isc[b]], 0.3, 3.0))
        res = np.array([float(m["n"] @ (p[m["b"]] - p[m["a"]])) - (eff(m, "a") - eff(m, "b")) for m in matches])
        ex = np.array([m["qa"] >= 2 and m["qb"] >= 2 for m in matches], bool)
        print(f"iter {it + 1}: {len(matches)} wall matches ({int(ex.sum())} contact-contact, before the solve "
              f"{np.median([m['off'] for m in matches]) if matches else 0:.2f} m apart), residual rms "
              f"{np.sqrt(np.mean(res ** 2)) if len(res) else float('nan'):.2f} m"
              + (f" (contact-contact {np.sqrt(np.mean(res[ex] ** 2)):.2f} m)" if ex.any() else "")
              + f", |r|<0.5 m for {np.mean(np.abs(res) < 0.5) * 100 if len(res) else 0:.0f}%")
    print("depth scales: " + " ".join(f"b{b}:{s[b]:.2f}" for b in bursts))
    if args.verbose:
        for m, r_ in zip(matches, res):
            print(f"   {m['a']}->{m['b']}: q{m['qa']}/q{m['qb']} d {eff(m, 'a'):5.1f}/{eff(m, 'b'):5.1f} m  "
                  f"was {m['off']:.2f} m apart, residual {r_:+.2f} m, area {m['area']:.0f}")
    fixed = poses0.copy(); fixed[:, 0] = p[:, 0]; fixed[:, 2] = p[:, 1]
    moved = np.linalg.norm(fixed[:, [0, 2]] - poses0[:, [0, 2]], axis=1)
    print(f"keyframes moved by median {np.median(moved):.2f} m, max {moved.max():.2f} m from the log path")
    if args.verbose:
        print("\n pair   log step   fitted step   change")
        for a, b in zip(bursts[:-1], bursts[1:]):
            s0 = poses0[b, [0, 2]] - poses0[a, [0, 2]]; s1 = p[b] - p[a]
            print(f" {a:2d}->{b:<2d}  {np.linalg.norm(s0):6.2f} m    {np.linalg.norm(s1):6.2f} m   {np.linalg.norm(s1 - s0):5.2f} m")
    np.save(md / "burst_poses_fixed.npy", fixed.astype(np.float32))
    np.save(md / "burst_scales.npy", s.astype(np.float32))
    report = dict(matches=len(matches), contact_contact=int(sum(m["qa"] >= 2 and m["qb"] >= 2 for m in matches)),
                  scales=[float(v) for v in s], rms=float(np.sqrt(np.mean(res ** 2))) if len(res) else None)
    (md / "walk_fit.json").write_text(json.dumps(report, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="#181820"); ax.set_facecolor("#181820")
    ax.plot(poses0[:, 0], poses0[:, 2], "-o", color="#9a9aa6", ms=4, label="from the input log")
    ax.plot(fixed[:, 0], fixed[:, 2], "-o", color="#ffb030", ms=5, label=f"fitted to walls ({len(matches)} matches)")
    for b in range(n):
        ax.text(fixed[b, 0] + 0.3, fixed[b, 2], f"{b} ×{s[b]:.2f}", color="#e6e6ea", fontsize=8)
    ax.set_aspect("equal"); ax.legend(frameon=False, labelcolor="#e6e6ea", fontsize=8); ax.tick_params(colors="#9a9aa6")
    ax.set_title(f"{args.map}: path fitted to walls; labels = burst and its depth scale", color="#e6e6ea", fontsize=10)
    plt.savefig(md / "pose_fit.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"-> {md / 'burst_poses_fixed.npy'}, {md / 'burst_scales.npy'}, {md / 'pose_fit.png'}")


if __name__ == "__main__":
    main()
