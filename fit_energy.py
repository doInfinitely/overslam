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


def pair_correspondences(bank, k, j, ratio=0.75, thr=1.5, min_inl=6):
    """Landmarks of keyframes k and j that are the same physical point: descriptor match (ratio
    test, mutual best), then only the matches agreeing with the one translation most of them
    agree on (within thr m).  Returns (idx_k, idx_j, shift) or None; shift is the mean of
    X_j - X_k over the kept matches: how far keyframe j's view sits from keyframe k's."""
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
    D = b["X"][pairs[:, 1]].astype(np.float64) - a["X"][pairs[:, 0]].astype(np.float64)
    dist = np.linalg.norm(D[:, None, :] - D[None, :, :], axis=2)
    seed = int(np.argmax((dist < thr).sum(1)))
    inl = dist[seed] < thr
    for _ in range(2):
        t = D[inl].mean(0); inl = np.linalg.norm(D - t, axis=1) < thr
    if inl.sum() < min_inl:
        return None
    return pairs[inl, 0], pairs[inl, 1], D[inl].mean(0)


def build_correspondences(bank, poses, radius=25.0, max_turn=75.0, ratio=0.75, thr=1.5, min_inl=6, log=print):
    """All keyframe pairs in reach of each other, matched.  Returns a list of
    dict(k, j, ik, ij, shift) and the number of pairs examined."""
    ks = sorted(bank.kf)
    out = []; n_pairs = 0; t0 = time.time()
    for a_i, k in enumerate(ks):
        for j in ks[a_i + 1:]:
            if math.hypot(bank.kf[k]["C"][0] - bank.kf[j]["C"][0], bank.kf[k]["C"][2] - bank.kf[j]["C"][2]) > radius:
                continue
            if abs(math.degrees(RL.wrap(bank.kf[k]["yaw"] - bank.kf[j]["yaw"]))) > max_turn:
                continue
            n_pairs += 1
            r = pair_correspondences(bank, k, j, ratio, thr, min_inl)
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
    ap.add_argument("--min-inliers", type=int, default=6)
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
    corr, n_pairs = build_correspondences(bank, P, a.radius, a.max_turn, thr=a.thr, min_inl=a.min_inliers)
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
