#!/usr/bin/env python3
"""Continuous mapping from the stream: the whole walk as a dense keyframe
sequence instead of a few bursts.

  py -3.12 stream_map.py --map kingsrow3 --maps-dir D:\\maps --log D:\\caps\\input3.jsonl
  then the usual:  plane_model.py --map kingsrow3_stream --maps-dir D:\\maps  (and fit_walk / fly_planes)

Per stream frame (6 fps, exact times): yaw and pitch from the mouse log,
anchored to the recorded burst yaws and corrected by the pitch offset
floor_speed.py measured.  Position by odometry: between consecutive frames
the floor-plane homography of a candidate step is exact, so the step
(forward, and sideways when A/D is held) that best warps frame i+1 onto
frame i is the motion; the keys gate it (no key, no step) and the key log
times the measured speed is the fallback when the floor gives no answer.

Keyframes every --kf-dist metres or --kf-turn degrees get DepthAnything and
are written as maps/<map>_stream/frames/burst_NNNN/ in the burst layout,
with burst_poses.npy and the map files copied, so plane_model.py,
fit_walk.py and fly_planes.py run on <map>_stream unchanged, with
keyframes a metre apart instead of bursts 3–10 m apart.

Writes also odometry.json (per-frame poses, source of each step) and
stream_path.png (odometry vs key-log reckoning).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

import carto_geom as G
from floor_odometry import Odometer, desktop_frames
from floor_speed import key_states

DA_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- orientation
def mouse_track(log_path, t_query_ns, k_yaw, k_pitch):
    """Integrated (yaw, pitch) at the query times, up to a constant each."""
    ts, dxs, dys = [], [], []
    with open(log_path) as f:
        for line in f:
            if '"mouse_move"' in line:
                e = json.loads(line)
                ts.append(int(e["t_wall_ns"])); dxs.append(int(e.get("dx", 0))); dys.append(int(e.get("dy", 0)))
    ts = np.array(ts, np.int64); cx = np.concatenate([[0], np.cumsum(dxs)]); cy = np.concatenate([[0], np.cumsum(dys)])
    idx = np.searchsorted(ts, np.asarray(t_query_ns, np.int64), side="right")
    return k_yaw * cx[idx], -k_pitch * cy[idx]


def anchor(values, t_values, anchors_t, anchors_v, circular):
    """Constant offset that maps the integrated track onto the recorded anchors."""
    at = np.interp(anchors_t, t_values, values)
    d = anchors_v - at
    if circular:
        return math.atan2(np.mean(np.sin(d)), np.mean(np.cos(d))), float(np.degrees(np.sqrt(np.mean(wrap(d - math.atan2(np.mean(np.sin(d)), np.mean(np.cos(d)))) ** 2))))
    off = float(np.median(d))
    return off, float(np.degrees(np.sqrt(np.mean((d - off) ** 2))))


# ----------------------------------------------------------------------------- DepthAnything
class DA:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(DA_MODEL)
        self.model = AutoModelForDepthEstimation.from_pretrained(DA_MODEL).to(self.dev).eval()
        print(f"DepthAnything on {self.dev}")

    def raw(self, bgr):
        from PIL import Image
        H, W = bgr.shape[:2]
        inputs = self.proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), return_tensors="pt")
        inputs = {k: v.to(self.dev) for k, v in inputs.items()}
        with self.torch.no_grad():
            d = self.model(**inputs).predicted_depth.squeeze().cpu().numpy().astype(np.float32)
        return cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow3"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None, help="output map name (default <map>_stream)")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None, help="camera height to start from (default: the map's calibrated value, else %.2f)" % G.CAMERA_H_DEFAULT)
    ap.add_argument("--kf-dist", type=float, default=1.0); ap.add_argument("--kf-turn", type=float, default=15.0)
    ap.add_argument("--odo-width", type=int, default=640, help="frame width for the odometry search")
    ap.add_argument("--min-score", type=float, default=0.3, help="tile consensus below this: the floor gives no answer and the keys decide")
    ap.add_argument("--game-speed", type=float, default=5.5, help="the game's walking speed (m/s): the ruler that sets the camera height; 0 keeps --cam-h")
    ap.add_argument("--gun-grow", type=int, default=16, help="px (at 1280) the weapon mask is widened by: it bobs while walking")
    ap.add_argument("--no-da", action="store_true", help="skip DepthAnything (keyframes without depth)")
    ap.add_argument("--tilt-margin", type=float, default=0.04, help="a sloped floor must beat the level one by this much consensus before the slope is believed (0 keeps the floor flat)")
    ap.add_argument("--tilt-every", type=int, default=3, help="test the floor's slope every this many measured steps")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    out = Path(args.maps_dir) / (args.out or f"{args.map}_stream")
    log_path = args.log or ("/mnt/d/caps/input.jsonl" if os.name != "nt" else r"D:\caps\input.jsonl")
    cal = json.loads((md / "calibration.json").read_text())
    k_yaw = float(cal["mouse_rad_per_px"]); k_pitch = float(cal.get("pitch_rad_per_px", k_yaw))
    fs = json.loads((md / "floor_speed.json").read_text()) if (md / "floor_speed.json").exists() else {}
    pitch_off = float(fs.get("pitch_offset_rad", 0.0) or 0.0)
    # The ruler is measured from a fixed reference height so the result does not depend on
    # an earlier calibration (which floor rows and tiles take part changes with the height).
    cam_h0 = float(args.cam_h or G.CAMERA_H_DEFAULT)
    if fs.get("cam_h"):
        print(f"previous calibration: camera {float(fs['cam_h']):.2f} m")
    speed = float(args.game_speed) if args.game_speed else (float(fs.get("speed", 0.0) or 0.0) or float(cal.get("move_speed", 5.5)))
    strafe_speed = speed
    print(f"pitch correction {math.degrees(pitch_off):+.1f}°, camera height to start from {cam_h0:.2f} m, key-log speed {speed:.2f} m/s")

    # stream frames
    st = [json.loads(l) for l in open(md / "stream" / "stream.jsonl")]
    files_all = [md / "stream" / s_["file"] for s_ in st]
    bad = set(desktop_frames(files_all))
    cut = len(st)
    while cut - 1 in bad:
        cut -= 1
    keep = [i for i in range(cut) if i not in bad]
    if len(keep) < len(st):
        print(f"stream: {len(st) - len(keep)} frames show the desktop (terminal in front of the game), dropped; {len(keep)} game frames remain")
    st = [st[i] for i in keep]
    t_ns = np.array([s_["t_wall_ns"] for s_ in st], np.int64)
    files = [md / "stream" / s_["file"] for s_ in st]
    n = len(files)
    # burst anchors: recorded yaw/pitch at the bursts' last grab times
    bp = np.load(md / "burst_poses.npy").astype(np.float64)
    bt = []
    for b in range(len(bp)):
        z = np.load(md / "frames" / f"burst_{b:04d}" / "depth.npz")
        bt.append(int(z["frame_t_ns"][-1]))
    bt = np.array(bt, np.float64)
    yaw_i, pitch_i = mouse_track(log_path, t_ns, k_yaw, k_pitch)
    yaw_off, yaw_rms = anchor(yaw_i, t_ns.astype(np.float64), bt, bp[:, 3], True)
    pitch_off_track, pitch_rms = anchor(pitch_i, t_ns.astype(np.float64), bt, bp[:, 4], False)
    yaw = (yaw_i + yaw_off) % (2 * math.pi)
    pitch = pitch_i + pitch_off_track + pitch_off
    print(f"orientation: mouse track anchored to {len(bt)} bursts (yaw rms {yaw_rms:.1f}°, pitch rms {pitch_rms:.1f}°)")

    keys = key_states(log_path)
    probe = cv2.imread(str(files[0])); H0, W0 = probe.shape[:2]
    Wo = args.odo_width; Ho = int(round(H0 * Wo / W0))
    K = G.intrinsics(G.focal_from_fov(args.fov, Wo), Wo, Ho)
    masks = G.load_screen_masks(md / "masks.npz", (Ho, Wo))
    masked = np.zeros((Ho, Wo), bool) if masks is None else masks["any"].copy()
    masked[int(0.68 * Ho):int(0.76 * Ho), int(0.44 * Wo):int(0.56 * Wo)] = True
    valid = ~Odometer.widen_mask(masked, int(round(args.gun_grow * Wo / 1280)))
    odo = Odometer(K, cam_h0, valid, tile=max(16, int(round(24 * Wo / 640))))

    def held_in(t0, t1):
        st_ = {"W": False, "A": False, "S": False, "D": False}; i = 0
        tot = {k: 0.0 for k in st_}; t = t0
        while i < len(keys) and keys[i][0] <= t0:
            st_[keys[i][1]] = keys[i][2]; i += 1
        while i < len(keys) and keys[i][0] <= t1:
            for k, v in st_.items():
                if v: tot[k] += (keys[i][0] - t) * 1e-9
            t = keys[i][0]; st_[keys[i][1]] = keys[i][2]; i += 1
        for k, v in st_.items():
            if v: tot[k] += (t1 - t) * 1e-9
        return tot

    src = ["start"]; scores = [1.0]
    tilts = [0.0]                  # floor slope along the view (rad) used for each step
    dys = [0.0]                    # height change of each step (at cam_h0)
    tilt_now = 0.0; tilt_hist = []; n_tilt = 0
    steps = [np.zeros(2)]          # floor-measured step vectors (at cam_h0), or None for key steps
    holds = [None]                 # key hold times per step
    clean = []                     # (speed at cam_h0, score) for W-only straight steps: the ruler
    gray_prev = cv2.cvtColor(cv2.resize(probe, (Wo, Ho), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    t_start = time.time(); n_floor = 0; n_keys = 0; n_still = 0; n_blocked = 0
    for i in range(1, n):
        g = cv2.cvtColor(cv2.resize(cv2.imread(str(files[i])), (Wo, Ho), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        dt = (t_ns[i] - t_ns[i - 1]) * 1e-9
        h = held_in(int(t_ns[i - 1]), int(t_ns[i])); holds.append(h)
        yaw0 = float(yaw[i - 1]); fwd_w = np.array([math.sin(yaw0), math.cos(yaw0)]); right_w = np.array([math.cos(yaw0), -math.sin(yaw0)])
        moving = (h["W"] + h["S"] + h["A"] + h["D"]) > 0.02
        if not moving:
            steps.append(np.zeros(2)); src.append("still"); scores.append(1.0); n_still += 1; tilts.append(tilt_now); dys.append(0.0)
        else:
            reach = 1.5 * speed * dt + 0.3
            fr = (-0.3, reach) if h["W"] >= h["S"] else (-reach, 0.3)
            lr = (-reach, reach) if (h["A"] + h["D"]) > 0.02 else (0.0, 0.0)
            r = odo.step(gray_prev, g, yaw0, float(pitch[i - 1]), float(yaw[i]), float(pitch[i]), fr, lr, tilt=tilt_now)
            if r is not None and r["score"] >= args.min_score:
                if abs(r["fwd"]) < 0.05 and abs(r["lat"]) < 0.05:
                    steps.append(np.zeros(2)); src.append("blocked"); scores.append(r["score"]); n_blocked += 1; tilts.append(tilt_now); dys.append(0.0)
                else:
                    # the floor's slope: every few good forward steps, try leaning the floor plane;
                    # a slope must beat the level floor clearly, and it is believed only when the
                    # last tests agree (a flat street votes level, a ramp votes its angle)
                    if args.tilt_margin > 0 and abs(r["fwd"]) >= 0.3 and r["score"] >= 0.4:
                        n_tilt += 1
                        if n_tilt % max(1, args.tilt_every) == 0:
                            t_best, s_best, s_level = odo.tilt_test(gray_prev, g, yaw0, float(pitch[i - 1]), float(yaw[i]), float(pitch[i]), r["fwd"], r["lat"])
                            vote = t_best if (np.isfinite(s_level) and s_best - s_level >= args.tilt_margin) else 0.0
                            tilt_hist.append(vote); tilt_hist = tilt_hist[-3:]
                            tilt_now = float(np.median(tilt_hist)) if len(tilt_hist) == 3 else tilt_now
                    steps.append(math.cos(tilt_now) * (r["fwd"] * fwd_w) + r["lat"] * right_w); dys.append(r["fwd"] * math.sin(tilt_now))
                    src.append("floor"); scores.append(r["score"]); n_floor += 1; tilts.append(tilt_now)
                    turn = abs(math.degrees(wrap(float(yaw[i]) - yaw0)))
                    if h["W"] / dt > 0.98 and (h["A"] + h["D"] + h["S"]) < 0.01 and turn < 3 and r["score"] >= 0.4 and tilt_now == 0.0:
                        clean.append((r["fwd"], dt, r["score"]))
            else:
                steps.append(None); src.append("keys"); scores.append(r["score"] if r else 0.0); n_keys += 1; tilts.append(tilt_now); dys.append(0.0)
        gray_prev = g
        if i % 40 == 0:
            print(f"  odometry {i}/{n - 1}: floor {n_floor}, keys {n_keys}, still {n_still}, blocked {n_blocked}  ({time.time() - t_start:.0f}s)")

    # The ruler: W-only straight steps say how fast the game walks in units of the
    # assumed camera height.  The game's speed is a constant, so this fixes the height.
    # distance over time, not the median of per-step speeds: a frame's grab-time jitter
    # shortens one interval and lengthens the next, and cancels in the sums
    cv = np.array([c[0] / c[1] for c in clean])
    v_meas = float(sum(c[0] for c in clean) / sum(c[1] for c in clean)) if len(cv) >= 5 else float("nan")
    if len(cv) >= 5:
        print(f"ruler: {len(cv)} W-only straight steps, {sum(c[0] for c in clean):.1f} m in {sum(c[1] for c in clean):.1f} s = {v_meas:.2f} m/s "
              f"with the camera at {cam_h0:.2f} m (per-step median {np.median(cv):.2f}, IQR {np.percentile(cv, 25):.2f}..{np.percentile(cv, 75):.2f})")
    if args.game_speed and len(cv) >= 5:
        cam_h = cam_h0 * args.game_speed / v_meas
        print(f"       the game walks at {args.game_speed:.2f} m/s, so the camera is {cam_h:.2f} m above the floor; all floor geometry scaled by {cam_h / cam_h0:.3f}")
    else:
        cam_h = cam_h0
        if not args.game_speed and len(cv) >= 5:
            speed = strafe_speed = v_meas
            print(f"       keeping the camera at {cam_h:.2f} m; the key-log speed becomes the measured {speed:.2f} m/s")
    scale = cam_h / cam_h0
    pos = np.zeros((n, 2)); reck = np.zeros((n, 2)); hgt = np.zeros(n)
    for i in range(1, n):
        yaw0 = float(yaw[i - 1]); fwd_w = np.array([math.sin(yaw0), math.cos(yaw0)]); right_w = np.array([math.cos(yaw0), -math.sin(yaw0)])
        h = holds[i]; key_step = (h["W"] - h["S"]) * speed * fwd_w + (h["D"] - h["A"]) * strafe_speed * right_w
        reck[i] = reck[i - 1] + key_step
        pos[i] = pos[i - 1] + (key_step if steps[i] is None else scale * steps[i])
        hgt[i] = hgt[i - 1] + scale * dys[i]
    n_sloped = int(sum(1 for t_ in tilts if t_ != 0.0))
    if n_sloped:
        print(f"floor slope: {n_sloped} steps on a sloped floor (up to {math.degrees(max(abs(t_) for t_ in tilts)):.0f} deg); floor height now {hgt[-1]:+.2f} m, range {hgt.min():+.2f}..{hgt.max():+.2f} m")
    else:
        print("floor slope: level throughout")
    L_odo = float(np.hypot(*np.diff(pos, axis=0).T).sum()); L_key = float(np.hypot(*np.diff(reck, axis=0).T).sum())
    print(f"odometry: {n - 1} steps, {n_floor} from the floor, {n_keys} from the keys, {n_still} still, {n_blocked} blocked; "
          f"path {L_odo:.1f} m (key-log reckoning {L_key:.1f} m)")

    # keyframes
    kf = [0]
    for i in range(1, n):
        if np.hypot(*(pos[i] - pos[kf[-1]])) >= args.kf_dist or abs(math.degrees(wrap(yaw[i] - yaw[kf[-1]]))) >= args.kf_turn:
            kf.append(i)
    print(f"{len(kf)} keyframes")
    da = None if args.no_da else DA()
    if out.exists():
        shutil.rmtree(out / "frames", ignore_errors=True)
        shutil.rmtree(out / "planes_cache", ignore_errors=True)      # keyframes change with the path
    (out / "frames").mkdir(parents=True, exist_ok=True)
    poses = []
    for k, i in enumerate(kf):
        d = out / "frames" / f"burst_{k:04d}"; d.mkdir(exist_ok=True)
        bgr = cv2.imread(str(files[i]))
        cv2.imwrite(str(d / "f00.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        pose = np.array([pos[i, 0], hgt[i], pos[i, 1], yaw[i], pitch[i]], np.float32)       # y = floor height under the camera
        arrs = dict(depth=np.full(bgr.shape[:2], np.nan, np.float16), pose=pose,
                    frame_t_ns=np.array([t_ns[i]], np.int64), frame_yaw=np.array([yaw[i]]), frame_pitch=np.array([pitch[i]]))
        if da is not None:
            arrs["da_raw"] = da.raw(bgr).astype(np.float16)
        np.savez_compressed(d / "depth.npz", **arrs)
        poses.append(pose)
        if (k + 1) % 20 == 0:
            print(f"  keyframes {k + 1}/{len(kf)} written")
    poses = np.array(poses, np.float32)
    np.save(out / "burst_poses.npy", poses)
    np.save(out / "burst_poses_fixed.npy", poses)
    np.save(out / "trajectory.npy", poses[:, [0, 2]])
    for name in ("calibration.json", "masks.npz"):
        if (md / name).exists():
            shutil.copy(md / name, out / name)
    (out / "floor_speed.json").write_text(json.dumps(dict(speed=speed, cam_h=cam_h, pitch_offset_rad=0.0, measured_speed_at_start_height=v_meas,
                                                           start_cam_h=cam_h0, note="pitch already corrected in the poses"), indent=1))
    fs_src = json.loads((md / "floor_speed.json").read_text()) if (md / "floor_speed.json").exists() else {}
    fs_src["cam_h"] = cam_h
    if args.game_speed and len(cv) >= 5:
        fs_src["speed"] = float(args.game_speed)        # the walk in the calibrated scale, for fix_poses
    (md / "floor_speed.json").write_text(json.dumps(fs_src, indent=1))
    (out / "odometry.json").write_text(json.dumps(dict(t_ns=t_ns.tolist(), x=pos[:, 0].tolist(), z=pos[:, 1].tolist(), y=hgt.tolist(), tilt=tilts,
                                                        yaw=yaw.tolist(), pitch=pitch.tolist(), source=src, score=scores,
                                                        keyframes=kf, path_m=L_odo, keylog_path_m=L_key, cam_h=cam_h, start_cam_h=cam_h0,
                                                        measured_speed_at_start_height=v_meas, clean_steps=len(cv)), indent=0))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 9), facecolor="#181820"); ax.set_facecolor("#181820")
    ax.plot(reck[:, 0], reck[:, 1], "-", color="#9a9aa6", lw=1, label=f"key log × {speed:.2f} m/s ({L_key:.0f} m)")
    ax.text(0.02, 0.02, f"camera {cam_h:.2f} m above the floor (from the {args.game_speed:.1f} m/s walk)" if args.game_speed and len(cv) >= 5 else f"camera {cam_h:.2f} m",
            transform=ax.transAxes, color="#9a9aa6", fontsize=8)
    cols = {"floor": "#69f0ae", "keys": "#ffb030", "still": "#9a9aa6", "blocked": "#ff5a46", "start": "#ffffff"}
    for i in range(1, n):
        ax.plot(pos[i - 1:i + 1, 0], pos[i - 1:i + 1, 1], "-", color=cols[src[i]], lw=2)
    kfp = pos[kf]; ax.plot(kfp[:, 0], kfp[:, 1], "o", color="#4fc3f7", ms=3, label=f"{len(kf)} keyframes")
    for b in range(len(bp)):
        j = int(np.argmin(np.abs(t_ns - bt[b]))); ax.text(pos[j, 0] + 0.5, pos[j, 1], f"b{b}", color="#e6e6ea", fontsize=8)
    ax.plot([], [], color="#69f0ae", lw=2, label="odometry: floor"); ax.plot([], [], color="#ffb030", lw=2, label="odometry: keys (floor unsure)")
    ax.set_aspect("equal"); ax.legend(frameon=False, labelcolor="#e6e6ea", fontsize=8); ax.tick_params(colors="#9a9aa6")
    ax.set_title(f"{args.map}: continuous path from the stream ({L_odo:.0f} m)", color="#e6e6ea", fontsize=10)
    plt.savefig(out / "stream_path.png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"-> {out}  (frames/, burst_poses.npy, odometry.json, stream_path.png)\n   next: plane_model.py --map {out.name} --maps-dir {args.maps_dir}")


if __name__ == "__main__":
    main()
