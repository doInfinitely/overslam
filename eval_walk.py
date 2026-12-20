#!/usr/bin/env python3
"""Score an odometry run against ground truth.

Ground truth is either the simulator's poses.json next to a stream (one entry per frame:
frame, t_ns, x, y, z, yaw, pitch; y is the camera's height unless --truth-y floor) or a
keyframe pose file of another map whose depth.npz carry frame_t_ns (a bundle-adjusted
burst_poses_fixed.npy), interpolated to the odometry's record times.

The odometry run is a live_map.py replay's folder (odometry.json).  Reported: the start-aligned
horizontal error over the walk (median, p90, end), the error per metre walked, the height
error, the yaw error, how the error splits by source, and the stairs trigger against the
truth's own vertical speed (frames where the truth climbs or descends faster than --climb m/s).
A figure (top-down paths, height over time, error over distance) goes next to the run.

  python3 eval_walk.py --run <maps>/k3_flat --truth /mnt/d/maps/kingsrow3_stream --truth-poses burst_poses_fixed.npy
  python3 eval_walk.py --run <maps>/sim_walk --truth D:/ow_assets/walks/demo   (poses.json inside)"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load_truth(truth_dir, pose_file=None, truth_y="camera", cam_h=1.32):
    """Returns dict(t (s), x, y_floor, z, yaw, pitch) of the truth, sorted by time."""
    truth_dir = Path(truth_dir)
    pj = truth_dir / "poses.json"
    if pose_file is None and pj.exists():
        d = json.loads(pj.read_text())
        if isinstance(d, dict) and "poses" in d:                 # the simulator's file: a header plus the list
            rows = d["poses"]
        else:
            rows = d if isinstance(d, list) else [dict(zip(d.keys(), v)) for v in zip(*d.values())]
        t = np.array([r["t_ns"] for r in rows], float) / 1e9
        y = np.array([r["y"] for r in rows], float)
        if truth_y == "camera":
            y = y - cam_h
        return dict(t=t, x=np.array([r["x"] for r in rows], float), y=y, z=np.array([r["z"] for r in rows], float),
                    yaw=np.array([r["yaw"] for r in rows], float), pitch=np.array([r.get("pitch", 0.0) for r in rows], float), kind="frames")
    P = np.load(truth_dir / (pose_file or "burst_poses_fixed.npy")).astype(np.float64)
    ts = []
    for k in range(len(P)):
        z = np.load(truth_dir / "frames" / f"burst_{k:04d}" / "depth.npz")
        ts.append(float(z["frame_t_ns"][0]) / 1e9)
    ts = np.array(ts); order = np.argsort(ts)
    return dict(t=ts[order], x=P[order, 0], y=P[order, 1], z=P[order, 2], yaw=P[order, 3], pitch=P[order, 4], kind="keyframes")


def interp_truth(T, t):
    """Truth at times t (linear in position, nearest in yaw to avoid wrap trouble)."""
    x = np.interp(t, T["t"], T["x"]); z = np.interp(t, T["t"], T["z"]); y = np.interp(t, T["t"], T["y"])
    i = np.clip(np.searchsorted(T["t"], t), 0, len(T["t"]) - 1)
    return x, y, z, T["yaw"][i], T["pitch"][i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a live_map replay folder (odometry.json)")
    ap.add_argument("--truth", required=True, help="folder with poses.json, or a map folder with the pose file and frames/*/depth.npz")
    ap.add_argument("--truth-poses", default=None, help="pose file inside --truth (keyframe truth)")
    ap.add_argument("--truth-y", default="camera", choices=("camera", "floor"), help="what y means in poses.json")
    ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--climb", type=float, default=0.3, help="truth vertical speed (m/s) that counts as stairs")
    ap.add_argument("--align", default="start", choices=("start", "none"), help="start: translate+rotate so the first second matches the truth")
    ap.add_argument("--plot", default=None, help="figure path (default <run>/eval_walk.png)")
    a = ap.parse_args()
    run = Path(a.run); o = json.loads((run / "odometry.json").read_text())
    cam_h = a.cam_h if a.cam_h is not None else float(o.get("cam_h", 1.32))
    t = np.array(o["t_ns"], float) / 1e9; x = np.array(o["x"]); y = np.array(o["y"]); z = np.array(o["z"]); yaw = np.array(o["yaw"]); src = np.array(o["source"])
    T = load_truth(a.truth, a.truth_poses, a.truth_y, cam_h)
    inside = (t >= T["t"][0] - 0.5) & (t <= T["t"][-1] + 0.5)
    if inside.sum() < 10:
        sys.exit(f"the run's times do not overlap the truth's ({t[0]:.0f}-{t[-1]:.0f} vs {T['t'][0]:.0f}-{T['t'][-1]:.0f} s)")
    t, x, y, z, yaw, src = t[inside], x[inside], y[inside], z[inside], yaw[inside], src[inside]
    tx, ty, tz, tyaw, tpitch = interp_truth(T, t)
    # alignment: the odometry starts at the origin looking "north" by definition; the truth has its own frame
    if a.align == "start":
        m = t <= t[0] + 1.0
        dyaw = float(np.median(wrap(tyaw[m] - yaw[m])))            # the truth's heading minus ours, at the start
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        xr = c * x + s_ * z; zr = -s_ * x + c * z                   # turn our path by dyaw (right-turn positive about y)
        dx = float(np.median(tx[m] - xr[m])); dz = float(np.median(tz[m] - zr[m])); dy = float(np.median(ty[m] - y[m]))
        x, z, y = xr + dx, zr + dz, y + dy; yaw = yaw + dyaw
    e = np.hypot(x - tx, z - tz); ey = y - ty; eyaw = np.degrees(wrap(yaw - tyaw))
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(tx), np.diff(tz)))]
    print(f"{run.name} against {T['kind']} truth: {len(t)} records over {t[-1]-t[0]:.0f} s, truth path {dist[-1]:.1f} m")
    print(f"  horizontal error: median {np.median(e):.2f} m, p90 {np.percentile(e, 90):.2f}, end {e[-1]:.2f}; per metre walked at the end {100 * e[-1] / max(dist[-1], 1e-6):.1f}%")
    print(f"  height error: median {np.median(np.abs(ey)):.2f} m, max {np.abs(ey).max():.2f}, end {ey[-1]:+.2f};  yaw error: median {np.median(np.abs(eyaw)):.2f} deg, end {eyaw[-1]:+.2f}")
    for s in ("floor", "keys", "stairs", "blocked"):
        m = src == s
        if m.sum() >= 3:
            step_o = np.hypot(np.diff(x), np.diff(z)); step_t = np.hypot(np.diff(tx), np.diff(tz)); mm = m[1:]
            print(f"  {s:8s} {m.sum():5d} frames: step length ratio ours/truth median {np.median(step_o[mm] / np.maximum(step_t[mm], 1e-3)):.2f}")
    # stairs: the truth's vertical speed against our stairs source
    vy = np.gradient(ty, t, edge_order=1) if len(t) > 2 else np.zeros_like(t)
    truth_stairs = np.abs(vy) > a.climb
    ours = src == "stairs"
    if truth_stairs.any() or ours.any():
        tp = int((truth_stairs & ours).sum()); print(f"  stairs: truth {int(truth_stairs.sum())} frames, ours {int(ours.sum())}, both {tp}; "
                                                    f"recall {tp / max(1, truth_stairs.sum()):.2f}, precision {tp / max(1, ours.sum()):.2f}; truth rise over the run {ty[-1] - ty[0]:+.2f} m, ours {y[-1] - y[0]:+.2f} m")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
        ax[0].plot(tx, tz, color="#9a9aa6", lw=2, label="truth"); ax[0].plot(x, z, color="#4fc3f7", lw=1.2, label="odometry")
        ax[0].scatter(x[ours], z[ours], color="#e040fb", s=10, zorder=3, label="stairs frames") if ours.any() else None
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x east (m)"); ax[0].set_ylabel("z north (m)"); ax[0].legend(); ax[0].grid(alpha=0.25); ax[0].set_title("top-down")
        ax[1].plot(t - t[0], ty, color="#9a9aa6", lw=2, label="truth floor height"); ax[1].plot(t - t[0], y, color="#4fc3f7", lw=1.2, label="odometry")
        ax[1].set_xlabel("s"); ax[1].set_ylabel("m"); ax[1].legend(); ax[1].grid(alpha=0.25); ax[1].set_title("height")
        ax[2].plot(dist, e, color="#ff5a46", lw=1.2, label="horizontal error"); ax[2].plot(dist, np.abs(ey), color="#ffb030", lw=1.2, label="height error")
        ax[2].set_xlabel("m walked (truth)"); ax[2].set_ylabel("m"); ax[2].legend(); ax[2].grid(alpha=0.25); ax[2].set_title("error over distance")
        fig.suptitle(f"{run.name} vs {Path(a.truth).name} ({T['kind']} truth)"); fig.tight_layout()
        out = a.plot or str(run / "eval_walk.png"); fig.savefig(out, dpi=110); print(f"  -> {out}")
    except Exception as ex:
        print(f"  (no figure: {ex!r})")


if __name__ == "__main__":
    main()
