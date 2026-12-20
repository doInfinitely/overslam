#!/usr/bin/env python3
"""The fit energy of a map: a landmark seen from two keyframes is placed twice in the world,
once with each keyframe's pose, and the two placements disagree by the error in Mei's position
and heading between the two.  The energy is the sum of those distances over every such pair.

Landmarks are the stereo points of each keyframe (frames/burst_k/stereo.npz, in the keyframe's
camera frame) with the SIFT descriptor under each (relocalize.LandmarkBank).  Two keyframes
within --radius m that look within --max-turn deg of each other are matched landmark to
landmark (ratio test, mutual best), and the matches are kept only where most of them agree on
one translation between the two placements (so a loop closed 4 m off still counts, a wrong
match does not).  Pairs are matched under --poses; the energy is then evaluated under those
poses and under any --also pose file with the same correspondences, so pose sets compare on
equal terms.

  python3 fit_energy.py --map kingsrow3_stream --maps-dir /mnt/d/maps \\
      --poses burst_poses_log.npy --also burst_poses_fixed.npy

Each keyframe's landmarks ride rigidly with its camera, so the energy is a function of the
poses alone: that is what the fitting step will minimise."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carto_geom as G
import relocalize as RL


def pair_correspondences(bank, k, j, ratio=0.75, thr=1.5, min_inl=8, max_shift=None, min_extent=1.0, ambiguity=0.5):
    """Landmarks of keyframes k and j that are the same physical point.  Single SIFT matches
    never count: descriptor matches (ratio test, mutual best) are kept only as a group that
    agrees on one translation between the two placements (within thr m), and the group must be
      - large: min_inl matches,
      - extended: its points span min_extent m (a window is not a landmark, a facade is),
      - unambiguous: no second group of half its size agrees on another translation (a
        repeating facade offers one at every period),
      - plausible: its shift is under max_shift m (what the odometry can have drifted between
        the two keyframes, from the path walked between them).
    Returns (idx_k, idx_j, shift) or None; shift is the mean of X_j - X_k over the group."""
    a, b = bank.kf[k], bank.kf[j]
    if len(a["des"]) < min_inl or len(b["des"]) < min_inl:
        return None
    m = bank.bf.knnMatch(a["des"], b["des"], k=2)
    good = {mm[0].queryIdx: mm[0].trainIdx for mm in m if len(mm) == 2 and mm[0].distance < ratio * mm[1].distance}
    if len(good) < min_inl:
        return None
    back = {mm[0].queryIdx: mm[0].trainIdx for mm in bank.bf.knnMatch(b["des"], a["des"], k=1) if mm}
    pairs = np.array([(i, t) for i, t in good.items() if back.get(t) == i], int).reshape(-1, 2)
    if len(pairs) < min_inl:
        return None
    Xa = a["X"][pairs[:, 0]].astype(np.float64); D = b["X"][pairs[:, 1]].astype(np.float64) - Xa
    dist = np.linalg.norm(D[:, None, :] - D[None, :, :], axis=2)
    support = (dist < thr).sum(1)
    seed = int(np.argmax(support))
    inl = dist[seed] < thr
    for _ in range(2):
        t = D[inl].mean(0); inl = np.linalg.norm(D - t, axis=1) < thr
    if inl.sum() < min_inl:
        return None
    rest = ~inl
    if rest.sum() >= min_inl and support[rest].max() >= max(min_inl, ambiguity * inl.sum()):
        return None                                              # another translation explains almost as many: a repeat
    ext = Xa[inl].max(0) - Xa[inl].min(0)
    if max(ext[0], ext[1], ext[2]) < min_extent:
        return None
    shift = D[inl].mean(0)
    if max_shift is not None and np.linalg.norm(shift) > max_shift:
        return None
    return pairs[inl, 0], pairs[inl, 1], shift


def build_correspondences(bank, poses, radius=25.0, max_turn=75.0, ratio=0.75, thr=1.5, min_inl=8, drift_base=1.0, drift_rate=0.12, log=print):
    """All keyframe pairs in reach of each other, matched.  Returns a list of
    dict(k, j, ik, ij, shift) and the number of pairs examined.  A pair's shift may not
    exceed drift_base + drift_rate * (path walked between the two keyframes)."""
    ks = sorted(bank.kf)
    P = np.asarray(poses, np.float64)
    cum = np.r_[0.0, np.cumsum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 2])))]       # path length up to each keyframe
    out = []; n_pairs = 0; t0 = time.time()
    for a_i, k in enumerate(ks):
        for j in ks[a_i + 1:]:
            if math.hypot(bank.kf[k]["C"][0] - bank.kf[j]["C"][0], bank.kf[k]["C"][2] - bank.kf[j]["C"][2]) > radius:
                continue
            if abs(math.degrees(RL.wrap(bank.kf[k]["yaw"] - bank.kf[j]["yaw"]))) > max_turn:
                continue
            n_pairs += 1
            r = pair_correspondences(bank, k, j, ratio, thr, min_inl, max_shift=drift_base + drift_rate * abs(cum[j] - cum[k]))
            if r is not None:
                out.append(dict(k=k, j=j, ik=r[0], ij=r[1], shift=r[2]))
    log(f"  {n_pairs} keyframe pairs in reach, {len(out)} with {min_inl}+ consistent matches, "
        f"{sum(len(c['ik']) for c in out):,} correspondences ({time.time() - t0:.0f}s)")
    return out, n_pairs


def energy(bank, corr, poses):
    """Sum of distances between the two placements, per correspondence, under these poses.
    Returns (E, distances array, per-pair mean distance array)."""
    place = {k: bank.place(k, poses[k]) for k in bank.kf}
    ds = []; per_pair = []
    for c in corr:
        d = np.linalg.norm(place[c["k"]][c["ik"]] - place[c["j"]][c["ij"]], axis=1)
        ds.append(d); per_pair.append(float(d.mean()))
    d = np.concatenate(ds) if ds else np.zeros(0)
    return float(d.sum()), d, np.array(per_pair)


def report(name, bank, corr, poses, log=print, top=6):
    E, d, pp = energy(bank, corr, poses)
    if not len(d):
        log(f"{name}: no correspondences"); return E
    log(f"fit energy under {name}: E = {E:,.1f} m over {len(d):,} correspondences  (mean {d.mean():.2f} m, median {np.median(d):.2f}, "
        f"p90 {np.percentile(d, 90):.2f}, max {d.max():.2f}; sum of squares {float((d ** 2).sum()):,.1f} m²)")
    gaps = np.array([c["j"] - c["k"] for c in corr]); n = np.array([len(c["ik"]) for c in corr])
    for lab, sel in (("neighbours, 1-3 apart", gaps <= 3), ("4-20 apart", (gaps > 3) & (gaps <= 20)), ("revisits, over 20 apart", gaps > 20)):
        if sel.any():
            dsel = np.concatenate([np.linalg.norm(bank.place(c["k"], poses[c["k"]])[c["ik"]] - bank.place(c["j"], poses[c["j"]])[c["ij"]], axis=1)
                                   for c, s_ in zip(corr, sel) if s_])
            log(f"    {lab:24s} {int(sel.sum()):4d} pairs, {len(dsel):6,} correspondences, E {dsel.sum():9,.1f} m, mean {dsel.mean():.2f} m")
    order = np.argsort(-pp * n)[:top]
    log(f"    heaviest keyframe pairs (k, j: n, mean distance, shift of j's view from k's in x/y/z):")
    for i in order:
        c = corr[i]; sh = c["shift"]
        log(f"      {c['k']:3d} {c['j']:3d}: {len(c['ik']):4d} pts, {pp[i]:.2f} m, shift ({sh[0]:+.2f}, {sh[1]:+.2f}, {sh[2]:+.2f})")
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--poses", default="burst_poses.npy", help="poses the correspondences are gated under, and the first energy")
    ap.add_argument("--also", nargs="*", default=[], help="more pose files to evaluate the same correspondences under")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--radius", type=float, default=25.0); ap.add_argument("--max-turn", type=float, default=75.0)
    ap.add_argument("--thr", type=float, default=1.5, help="matches must agree with the pair's consensus shift within this (m)")
    ap.add_argument("--min-inliers", type=int, default=8)
    ap.add_argument("--drift-rate", type=float, default=0.12, help="a pair's shift may not exceed 1 m + this share of the path walked between its keyframes")
    ap.add_argument("--save", default=None, help="write the correspondences here (npz) for the fitting step")
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md, 1.32)
    P = np.load(md / a.poses).astype(np.float64)
    bank = RL.LandmarkBank(md, cam_h, a.fov)
    t0 = time.time(); n_land = 0
    for k in range(len(P)):
        n_land += bank.add_keyframe(k, P[k])
    print(f"{a.map}: {len(bank.kf)} keyframes with landmarks, {n_land:,} landmarks, camera {cam_h:.2f} m ({time.time() - t0:.0f}s)")
    corr, n_pairs = build_correspondences(bank, P, a.radius, a.max_turn, thr=a.thr, min_inl=a.min_inliers, drift_rate=a.drift_rate)
    report(a.poses, bank, corr, P)
    for other in a.also:
        Q = np.load(md / other).astype(np.float64)
        if len(Q) < len(P):
            print(f"{other}: only {len(Q)} poses, skipped"); continue
        report(other, bank, corr, Q)
    if a.save:
        np.savez_compressed(a.save, k=np.array([c["k"] for c in corr]), j=np.array([c["j"] for c in corr]),
                            ik=np.concatenate([c["ik"] for c in corr]) if corr else np.zeros(0, int), ij=np.concatenate([c["ij"] for c in corr]) if corr else np.zeros(0, int),
                            n=np.array([len(c["ik"]) for c in corr]), shift=np.array([c["shift"] for c in corr]).reshape(-1, 3), poses=a.poses)
        print(f"-> {a.save}")


if __name__ == "__main__":
    main()
