#!/usr/bin/env python3
"""Re-integrate the walked path from the input log, over the whole time
between bursts.

  py -3.12 fix_poses.py --map kingsrow2 --log D:\\caps\\input.jsonl
  (WSL)  python fix_poses.py --map kingsrow2 --log /mnt/d/caps/input.jsonl --frames-dir /mnt/c/.../maps/kingsrow2/frames

Why: the loop used to count W only inside burst windows, which lost the
walking between bursts.  Here the whole log is replayed between bursts.
The speed comes from floor_speed.py (pixels of floor walked per second,
the second ruler next to the Ice Wall) when it has run, else from the
bootstrap's calibration; --move-speed overrides.

How: burst times come from the saved frames' file times (the frame saver
writes each burst right after it ends; the small constant lag is fitted by
matching the mouse-integrated yaw to the yaw recorded per burst, which also
confirms the mouse sign).  Then W/S/A/D key events and mouse moves from the
log are replayed between consecutive burst times: velocity = forward
(W−S) × move_speed along the current yaw plus strafe (D−A) × strafe_speed
sideways, normalised to move_speed on diagonals, yaw from the mouse at
mouse_rad_per_px, re-anchored to the recorded yaw at every burst.

Writes burst_poses_fixed.npy (same layout as burst_poses.npy; yaw, pitch,
y unchanged), burst_times.json, and pose_fix.png.  plane_model.py uses the
fixed poses automatically when the file exists.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def read_log(path):
    mouse_t, mouse_dx = [], []
    keys = []                                  # (t_ns, name, is_down)
    with open(path, "r") as f:
        for line in f:
            if '"mouse_move"' in line:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                mouse_t.append(int(e["t_wall_ns"])); mouse_dx.append(int(e.get("dx", 0)))
            elif '"type":"key"' in line:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("name") in ("W", "A", "S", "D") and not e.get("repeat"):
                    keys.append((int(e["t_wall_ns"]), e["name"], e["event"] == "down"))
    return np.array(mouse_t, np.int64), np.array(mouse_dx, np.int64), keys


def burst_times(frames_dir, n):
    t = []
    for b in range(n):
        f = Path(frames_dir) / f"burst_{b:04d}" / "f00.jpg"
        t.append(os.stat(f).st_mtime if f.exists() else np.nan)
    return np.array(t, np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--log", default=None, help="input.jsonl from log-input.sh (default D:\\caps\\input.jsonl or /mnt/d/caps/input.jsonl)")
    ap.add_argument("--frames-dir", default=None, help="frames folder whose file times are original (default maps/<map>/frames)")
    ap.add_argument("--lag", type=float, default=None, help="seconds between a burst's end and its frame file time (default: fitted 0..3 s)")
    ap.add_argument("--move-speed", type=float, default=None); ap.add_argument("--strafe-speed", type=float, default=None)
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    poses = np.load(md / "burst_poses.npy").astype(np.float64)
    n = len(poses)
    cal = json.loads((md / "calibration.json").read_text()) if (md / "calibration.json").exists() else {}
    k_yaw = float(cal.get("mouse_rad_per_px", 0.00023))
    boot = cal.get("move_speed")
    floor_json = md / "floor_speed.json"
    measured = json.loads(floor_json.read_text()).get("speed") if floor_json.exists() else None
    if args.move_speed:
        v_f, src = float(args.move_speed), "--move-speed"
    elif measured:
        v_f, src = float(measured), "floor_speed.py (floor pixel shift)"
    elif boot:
        v_f, src = float(boot), "calibration.json (Ice Wall bootstrap)"
    else:
        raise SystemExit("no walking speed: run floor_speed.py or pass --move-speed")
    v_s = args.strafe_speed or v_f
    log_path = args.log or ("/mnt/d/caps/input.jsonl" if os.name != "nt" else r"D:\caps\input.jsonl")
    print(f"speeds: forward {v_f:.2f} m/s, strafe {v_s:.2f} m/s from {src}"
          + (f"; the Ice Wall bootstrap measured {boot:.2f}" if boot and src != "calibration.json (Ice Wall bootstrap)" else "")
          + f"; yaw {k_yaw * 1e3:.4f} mrad/px")
    mt, mdx, keys = read_log(log_path)
    print(f"log: {len(mt):,} mouse moves, {len(keys)} W/A/S/D events")

    # burst times: the last grab time stored in depth.npz (exact), else file times (lag fitted)
    fdir = Path(args.frames_dir or md / "frames")
    exact = []
    for b in range(n):
        f = fdir / f"burst_{b:04d}" / "depth.npz"
        if f.exists():
            z = np.load(f)
            if "frame_t_ns" in z.files and len(z["frame_t_ns"]):
                exact.append(int(z["frame_t_ns"][-1]) * 1e-9); continue
        exact.append(np.nan)
    exact = np.array(exact)
    use_exact = np.isfinite(exact).all()
    if use_exact:
        tfile = exact
        print("burst times from the saved per-frame grab times")
    else:
        tfile = burst_times(fdir, n)
        if np.nanmax(tfile) - np.nanmin(tfile) < 2.0:
            raise SystemExit("frame file times are not the originals (all within 2 s); point --frames-dir at the capture folder")
    (md / "burst_times.json").write_text(json.dumps({"burst_end_unix": tfile.tolist(), "exact": bool(use_exact)}, indent=1))

    # cumulative mouse yaw: yaw(t) = C + k * cumdx(t)
    cum = np.concatenate([[0], np.cumsum(mdx)])
    def cumdx_at(t_ns):
        i = np.searchsorted(mt, t_ns, side="right")
        return cum[i]

    def yaw_err(lag, sign):
        tb = (tfile - lag) * 1e9
        y = sign * k_yaw * np.array([cumdx_at(int(t)) for t in tb])
        off = np.arctan2(np.mean(np.sin(poses[:, 3] - y)), np.mean(np.cos(poses[:, 3] - y)))
        return float(np.sqrt(np.mean(wrap(poses[:, 3] - (y + off)) ** 2))), off
    best = None
    lags = [0.0] if use_exact else ([args.lag] if args.lag is not None else np.arange(0.0, 3.01, 0.05))
    for sign in (1.0, -1.0):
        for lag in lags:
            e, off = yaw_err(lag, sign)
            if best is None or e < best[0]:
                best = (e, lag, sign, off)
    e, lag, sign, off = best
    print(f"burst time = file time − {lag:.2f} s; mouse sign {'+' if sign > 0 else '−'}; recorded yaws matched to {math.degrees(e):.1f}° rms")
    tb_ns = ((tfile - lag) * 1e9).astype(np.int64)

    # replay keys + mouse between bursts
    ev = sorted([(t, "k", nm, dn) for t, nm, dn in keys] + [(int(t), "m", int(dx), 0) for t, dx in zip(mt, mdx)])
    state = {"W": False, "A": False, "S": False, "D": False}
    # key state at the first burst: replay everything before it
    fixed = poses.copy()
    pitch_off = 0.0
    if floor_json.exists():
        pitch_off = float(json.loads(floor_json.read_text()).get("pitch_offset_rad", 0.0) or 0.0)
        if pitch_off:
            fixed[:, 4] = poses[:, 4] + pitch_off
            print(f"pitch corrected by {math.degrees(pitch_off):+.1f}° (floor_speed.py)")
    pos = poses[0, [0, 2]].copy()
    j = 0
    while j < len(ev) and ev[j][0] < tb_ns[0]:
        if ev[j][1] == "k":
            state[ev[j][2]] = ev[j][3]
        j += 1
    steps = []
    for b in range(1, n):
        t = tb_ns[b - 1]; yaw = float(poses[b - 1, 3]); t_end = tb_ns[b]
        held = {"W": 0.0, "A": 0.0, "S": 0.0, "D": 0.0}
        def advance(to):
            nonlocal pos, t
            dt = (to - t) * 1e-9
            if dt > 0:
                f = (1 if state["W"] else 0) - (1 if state["S"] else 0)
                s = (1 if state["D"] else 0) - (1 if state["A"] else 0)
                if f or s:
                    v = f * v_f * np.array([math.sin(yaw), math.cos(yaw)]) + s * v_s * np.array([math.cos(yaw), -math.sin(yaw)])
                    if f and s:
                        v *= v_f / max(np.linalg.norm(v), 1e-9)
                    pos = pos + v * dt
                for kname in held:
                    if state[kname]:
                        held[kname] += dt
            t = to
        while j < len(ev) and ev[j][0] <= t_end:
            te, kind, a1, a2 = ev[j]
            advance(te)
            if kind == "k":
                state[a1] = a2
            else:
                yaw += sign * k_yaw * a1
            j += 1
        advance(t_end)
        fixed[b, 0], fixed[b, 2] = pos
        rec = np.hypot(*(poses[b, [0, 2]] - poses[b - 1, [0, 2]]))
        new = np.hypot(*(fixed[b, [0, 2]] - fixed[b - 1, [0, 2]]))
        steps.append((b - 1, b, (t_end - tb_ns[b - 1]) * 1e-9, held, rec, new))
    print("\n pair   gap    W     A     S     D     recorded  re-integrated")
    for a, b, gap, held, rec, new in steps:
        print(f" {a:2d}->{b:<2d} {gap:4.1f}s  {held['W']:4.1f}  {held['A']:4.1f}  {held['S']:4.1f}  {held['D']:4.1f}    {rec:5.2f} m     {new:5.2f} m")
    tot_rec = sum(s[4] for s in steps); tot_new = sum(s[5] for s in steps)
    print(f"\npath length {tot_rec:.1f} m recorded -> {tot_new:.1f} m re-integrated ({tot_new / max(tot_rec, 1e-6):.1f}x)")
    np.save(md / "burst_poses_fixed.npy", fixed.astype(np.float32))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="#181820"); ax.set_facecolor("#181820")
    ax.plot(poses[:, 0], poses[:, 2], "-o", color="#9a9aa6", ms=4, label="recorded (inside burst windows only)")
    ax.plot(fixed[:, 0], fixed[:, 2], "-o", color="#ffb030", ms=5, label="re-integrated from the input log")
    for b in range(n):
        ax.text(fixed[b, 0] + 0.3, fixed[b, 2], str(b), color="#e6e6ea", fontsize=9)
        ax.annotate("", xy=(fixed[b, 0] + 2 * math.sin(fixed[b, 3]), fixed[b, 2] + 2 * math.cos(fixed[b, 3])),
                    xytext=(fixed[b, 0], fixed[b, 2]), arrowprops=dict(arrowstyle="-|>", color="#40c0ff", lw=1))
    ax.set_aspect("equal"); ax.legend(frameon=False, labelcolor="#e6e6ea", fontsize=8); ax.tick_params(colors="#9a9aa6")
    ax.set_xlabel("x east (m)", color="#9a9aa6"); ax.set_ylabel("z north (m)", color="#9a9aa6")
    ax.set_title(f"{args.map}: walked path (blue = view direction)", color="#e6e6ea", fontsize=10)
    plt.savefig(md / "pose_fix.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"-> {md / 'burst_poses_fixed.npy'}, {md / 'burst_times.json'}, {md / 'pose_fix.png'}")


if __name__ == "__main__":
    main()
