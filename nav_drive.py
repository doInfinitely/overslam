"""nav_drive: the planner drives Mei.

Runs on the game box beside live_map.py (its map server at --server) and nav_live.py --tail (the planner).  Reads
Mei's pose from /api/state, the planner's ground, frontier runs and path from /api/nav, and sets goals through
/api/nav/goal.  Sends only W, A, D and relative mouse moves (never S: she turns and goes forward) (pydirectinput, as mei_cartographer does); the game
must be the foreground window.

  wiggle    once at the start: rapid A-D taps on the spot with a --wiggle-deg look left and right, so the mapper
            gets a couple of keyframes; again only if the planner still has no world ten seconds later;
  goals     the frontier run with the best cells-per-metre-away (big and near, at least --min-goal m away, --min-run cells,
            not tried in the last --retry-after s);
            a goal is reached within --reach m, abandoned when the planner finds no path for --no-path-after s or
            Mei is stuck (--stuck-after s without moving --stuck-m);
  following pure pursuit on the planner's path: the point --lookahead m ahead gives the heading; the whole heading
            error is turned in one go (closed loop on the mapper's yaw, judged again after --turn-settle s), W is held
            while the heading error is under --go-deg and released over --stop-deg;
  bumper    the screen grabbed at full rate, DepthAnything on it, the clearance straight ahead at body height and its
            closing speed: W is released the instant the clearance now, or --horizon s ahead, falls under --bumper-m or
            the time to collision under --ttc; W is pulsed at half duty within --slow-m; after a stop the goal is kept
            through one rebuild (the new keyframes put the wall into the ground model) and given up at a second wall;
  off map   when the planner has no ground under the player, or the pose is --off-map-m from any known cell (a wall
            took the odometry), she heads straight for the nearest known cell, bumper on, and the goal is asked again;
  stop      F8 (or Ctrl-C) releases every key and exits; --dry only prints the decisions.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import re
import struct
import sys
import time
import urllib.request

import numpy as np

VK_F8 = 0x77


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Http:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def get_json(self, path):
        with urllib.request.urlopen(self.base + path, timeout=2.0) as r:
            return json.loads(r.read().decode())

    def get_nav(self, version):
        req = urllib.request.Request(self.base + "/api/nav" + (f"?v={version}" if version is not None else ""))
        try:
            with urllib.request.urlopen(req, timeout=4.0) as r:
                if r.status != 200:
                    return None
                raw = r.read(); ver = r.headers.get("X-Nav-Version")
        except urllib.error.HTTPError as e:
            if e.code in (204, 304):
                return None
            raise
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        hl = struct.unpack("<I", raw[:4])[0]; hdr = json.loads(raw[4:4 + hl]); off = 4 + hl
        cells = np.frombuffer(raw[off:off + hdr["n_cells"] * 12], np.float32).reshape(-1, 3); off += hdr["n_cells"] * 12
        flags = np.frombuffer(raw[off:off + hdr["n_cells"]], np.uint8); off += hdr["n_cells"]
        runs = np.frombuffer(raw[off:off + hdr["n_runs"] * 20], np.float32).reshape(-1, 5); off += hdr["n_runs"] * 20
        path = np.frombuffer(raw[off:off + hdr["n_path"] * 12], np.float32).reshape(-1, 3)
        return dict(hdr=hdr, cells=cells, flags=flags, runs=runs, path=path, version=ver)

    def post_json(self, path, obj):
        req = urllib.request.Request(self.base + path, data=json.dumps(obj).encode(), method="POST")
        with urllib.request.urlopen(req, timeout=1.0) as r:
            return json.loads(r.read().decode())

    def post_goal(self, goal):
        """Never raises: a failed post is reported and retried at the next refresh."""
        data = json.dumps(goal if goal else {}).encode(); req = urllib.request.Request(self.base + "/api/nav/goal", data=data, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print(f"goal post failed: {e}", flush=True); return None


class Inputs:
    """W A S D and the mouse, nothing else."""
    ALLOWED = ("w", "a", "d")

    def __init__(self, dry):
        self.dry = dry; self.held = set()
        if not dry:
            import pydirectinput
            pydirectinput.FAILSAFE = False; pydirectinput.PAUSE = 0; self.pdi = pydirectinput

    def hold(self, key, down=True):
        assert key in self.ALLOWED
        if down and key in self.held or (not down and key not in self.held):
            return
        (self.held.add if down else self.held.discard)(key)
        if not self.dry:
            (self.pdi.keyDown if down else self.pdi.keyUp)(key)

    def look(self, dx, dy=0):
        if not self.dry and (dx or dy):
            self.pdi.moveRel(int(round(dx)), int(round(dy)), relative=True)

    def release_all(self):
        for k in list(self.held):
            self.hold(k, False)


class Bumper:
    """What is straight ahead at body height, as often as the GPU allows, and whether it is closing: the screen grabbed
    directly (mss, like the mapper), DepthAnything at --bumper-width, the floor line for metres, the near end of the
    depths in a central box (--bumper-deg each side, the rows of 0.6-1.6 m above the floor at the test distance).  The
    clearance history gives the closing speed; the bumper trips on the clearance predicted --horizon s ahead or on the
    time to collision, and releases W itself the moment it does.  .clear, .speed, .ttc, .t for the log."""

    def __init__(self, http, inp, md, fov=103.0, width=320, box_deg=18.0, cam_h=1.32, d_ref=1.6, stop_m=1.2, horizon=0.3, ttc_s=0.5):
        import threading
        import carto_geom as G
        import stream_map as SM
        self.http = http; self.inp = inp; self.G = G; self.da = SM.DA(); self.W = width; self.H = int(round(width * 9 / 16)); self.K = G.intrinsics(G.focal_from_fov(fov, self.W), self.W, self.H); self.cam_h = cam_h
        masks = G.load_screen_masks(f"{md}/masks.npz" if md else None, (self.H, self.W)); self.mask = masks["any"] if masks is not None else np.zeros((self.H, self.W), bool)
        half = int(round(math.tan(math.radians(box_deg)) * self.K[0, 0])); self.cols = (self.W // 2 - half, self.W // 2 + half); self.d_ref = d_ref
        self.stop_m = stop_m; self.horizon = horizon; self.ttc_s = ttc_s
        self.clear = None; self.speed = 0.0; self.ttc = None; self.t = 0.0; self.pitch = 0.0; self.fit = None; self.fit_pending = 0; self.n = 0; self.err = ""; self.hist = []; self.tripped = False; self.armed = False; self.ms = 0.0; self.hits = 0
        self.sct = None; self.hints = True
        try:
            import mss
            self.sct = (getattr(mss, "MSS", None) or mss.mss)(); self.mon = self.sct.monitors[1]
        except Exception as e:
            self.err = f"no screen grab ({e}); frames from the server"
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def grab(self):
        import cv2
        if self.sct is not None:
            shot = self.sct.grab(self.mon); return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        with urllib.request.urlopen(self.http.base + "/api/frame.jpg", timeout=2.0) as r:
            return cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)

    def clearance(self, bgr, pitch):
        import cv2
        G = self.G; frame = cv2.resize(bgr, (self.W, self.H), interpolation=cv2.INTER_AREA); raw = self.da.raw(frame)
        fit = G.fit_floor_disparity(raw, self.K, cam_h=self.cam_h, step=1, pitch=pitch, min_pts=60)
        if fit is not None and fit["frac"] >= 0.3:
            # the floor line jitters frame to frame and the metres with it: a slow average, and a jump of more than 30% in
            # the scale is taken only when it persists
            if self.fit is None:
                self.fit = (fit["a"], fit["b"]); self.fit_pending = 0
            elif abs(fit["a"] - self.fit[0]) > 0.3 * self.fit[0]:
                self.fit_pending += 1
                if self.fit_pending >= 4:
                    self.fit = (fit["a"], fit["b"]); self.fit_pending = 0
            else:
                self.fit = (0.8 * self.fit[0] + 0.2 * fit["a"], 0.8 * self.fit[1] + 0.2 * fit["b"]); self.fit_pending = 0
        if self.fit is None:
            return None
        z = G.da_to_metric(raw, self.fit[0], self.fit[1], d_min=0.2, d_max=30.0)
        f = self.K[1, 1]; cy = self.K[1, 2]; rows = []
        for y in (0.6, 1.6):
            el = math.atan2(y - self.cam_h, self.d_ref) + pitch; rows.append(cy - f * math.tan(el))
        r0 = int(max(0, min(rows))); r1 = int(min(self.H - 1, max(rows))); c0, c1 = self.cols
        box = z[r0:r1 + 1, c0:c1 + 1]; m = np.isfinite(box) & ~self.mask[r0:r1 + 1, c0:c1 + 1]
        if m.sum() < 30:
            return None
        return float(np.percentile(box[m], 8))

    def _run(self):
        while True:
            try:
                t0 = time.time(); bgr = self.grab()
                if bgr is None:
                    time.sleep(0.05); continue
                c = self.clearance(bgr, self.pitch); t1 = time.time(); self.n += 1; self.ms = 0.8 * self.ms + 0.2 * (t1 - t0) * 1000 if self.ms else (t1 - t0) * 1000
                if c is None:
                    continue
                # a reading that implies closing faster than Mei can walk is noise: kept out of the history
                if self.hist and (self.hist[-1][1] - c) / max(1e-3, t1 - self.hist[-1][0]) > 8.0:
                    self.n_out = getattr(self, "n_out", 0) + 1; continue
                self.hist.append((t1, c)); self.hist = [h for h in self.hist if t1 - h[0] <= 0.5]; self.t = t1
                c_med = float(np.median([h[1] for h in self.hist[-3:]])); self.clear = c_med
                # closing speed from the last half second (a line through the history), the clearance predicted --horizon
                # ahead, the time to collision; two consecutive readings in the red trip it while the driver is walking
                if len(self.hist) >= 3:
                    ts = np.array([h[0] for h in self.hist]); cs = np.array([h[1] for h in self.hist]); slope = np.polyfit(ts - ts[0], cs, 1)[0]; self.speed = max(0.0, min(8.0, -slope))
                else:
                    self.speed = 0.0
                self.ttc = (c_med / self.speed) if self.speed > 0.5 else None; self.armed = "w" in self.inp.held
                if self.hints:
                    try:
                        self.http.post_json("/api/odo/hint", dict(t=t1, clear=c_med))         # the odometer: no phantom motion into what is this close
                    except Exception:
                        pass
                pred = c_med - self.speed * self.horizon
                red = c_med < self.stop_m or pred < self.stop_m or (self.ttc is not None and self.ttc < self.ttc_s)
                self.hits = self.hits + 1 if red else 0
                if ("w" in self.inp.held) and self.hits >= 2:
                    if not self.tripped:
                        self.inp.hold("w", False)                                        # now, not at the next tick
                    self.tripped = True
            except Exception as e:
                self.err = str(e); time.sleep(0.3)


def f8_pressed():
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8765", help="the mapper's map server (127.0.0.1, not localhost: on Windows localhost tries IPv6 first and each call waited 2 s)"); ap.add_argument("--map", default=None); ap.add_argument("--maps-dir", default="D:\\maps")
    ap.add_argument("--rad-per-px", type=float, default=None, help="mouse calibration (default: the map's calibration.json mouse_rad_per_px)")
    ap.add_argument("--seed-burst", type=float, default=0.08, help="seconds of each A or D tap in the wiggle"); ap.add_argument("--wiggle-taps", type=int, default=16, help="taps in the wiggle (A D A D ...)")
    ap.add_argument("--wiggle-deg", type=float, default=16.0, help="the look each way during the wiggle (the mapper keyframes every 15 deg)")
    ap.add_argument("--min-goal", type=float, default=4.0); ap.add_argument("--min-run", type=int, default=10, help="frontier runs smaller than this are not goals"); ap.add_argument("--wander-min", type=float, default=6.0); ap.add_argument("--wander-max", type=float, default=15.0); ap.add_argument("--reach", type=float, default=1.2); ap.add_argument("--retry-after", type=float, default=120.0)
    ap.add_argument("--no-path-after", type=float, default=20.0); ap.add_argument("--stuck-after", type=float, default=1.2, help="W held this long without --stuck-m of progress means blocked"); ap.add_argument("--stuck-m", type=float, default=0.5)
    ap.add_argument("--lookahead", type=float, default=1.2); ap.add_argument("--go-deg", type=float, default=35.0); ap.add_argument("--stop-deg", type=float, default=60.0)
    ap.add_argument("--bumper-m", type=float, default=1.2, help="the bumper trips when the clearance straight ahead at body height, now or --horizon s ahead, is under this (0: no bumper)")
    ap.add_argument("--bumper-deg", type=float, default=18.0, help="half-width of the bumper's box about the view's centre"); ap.add_argument("--bumper-width", type=int, default=320, help="DepthAnything width for the bumper (speed)")
    ap.add_argument("--horizon", type=float, default=0.3, help="the bumper predicts the clearance this far ahead from the closing speed"); ap.add_argument("--ttc", type=float, default=0.5, help="the bumper trips under this time to collision (s)")
    ap.add_argument("--goal-refresh", type=float, default=2.0, help="the goal is re-posted with her live pose this often (s), so the planner plans from where she is")
    ap.add_argument("--tiny-start", type=int, default=50, help="a planner start that reaches fewer cells than this is a scrap: walk to the main piece instead")
    ap.add_argument("--off-map-m", type=float, default=1.5, help="the pose farther than this from any known cell of the main piece counts as off the map: head back to it")
    ap.add_argument("--slow-m", type=float, default=3.5, help="W is pulsed at half duty while anything is nearer than this ahead"); ap.add_argument("--rebuild-wait", type=float, default=4.0, help="after a bumper stop, wait this long for the planner to route around the wall")
    ap.add_argument("--deadband-deg", type=float, default=4.0, help="heading errors under this are left alone"); ap.add_argument("--turn-settle", type=float, default=0.7, help="seconds after a turn before the heading is judged again (the mapper's yaw lags the mouse)")
    ap.add_argument("--chunk-px", type=float, default=800.0, help="a turn is sent in mouse moves of at most this many pixels, back to back")
    ap.add_argument("--turn-sign", type=int, default=0, help="+1 or -1: the sense of the mapper's yaw against the mouse; 0 measures it during the wiggle")
    ap.add_argument("--no-hints", action="store_true", help="path A only: do not tell the odometer the clearance ahead or when she was blocked (path B)")
    ap.add_argument("--dry", action="store_true", help="decide and print, send nothing"); ap.add_argument("--max-secs", type=float, default=0.0, help="stop after this long (0: never)")
    a = ap.parse_args()
    k_yaw = a.rad_per_px
    if k_yaw is None and a.map:
        try:
            k_yaw = float(json.load(open(f"{a.maps_dir.rstrip(chr(92))}\\{a.map}\\calibration.json" if "\\" in a.maps_dir or ":" in a.maps_dir else f"{a.maps_dir}/{a.map}/calibration.json"))["mouse_rad_per_px"])
        except Exception as e:
            print(f"calibration not read ({e}); using the default", flush=True)
    k_yaw = k_yaw or 0.00023271
    http = Http(a.server); inp = Inputs(a.dry); hints_on = not a.no_hints; bumper = Bumper(http, inp, (a.maps_dir.rstrip("\\/") + ("\\" if "\\" in a.maps_dir or ":" in a.maps_dir else "/") + a.map) if a.map else None, width=a.bumper_width, box_deg=a.bumper_deg, d_ref=a.bumper_m + 0.4, stop_m=a.bumper_m, horizon=a.horizon, ttc_s=a.ttc) if a.bumper_m > 0 else None; nav = None; nav_ver = None; goal = None; goal_set_t = 0.0; tried = {}; seeded = False; seed_t0 = None; seed_phase = 0
    last_move = (None, 0.0); stuck_until = 0.0; turn_until = 0.0; bumped = 0; trips = {}; n_ticks = 0; t_state = 0.0; last_goal_post = 0.0; t_start = time.time(); last_log = 0.0; last_nav_poll = 0.0; seeded_at = 0.0; wig_i = 0; ticks = 0; t_ticks = time.time()
    turn_sign = float(a.turn_sign) if a.turn_sign else 1.0
    if bumper is not None:
        bumper.hints = hints_on
    print(f"nav_drive: {a.server}, {k_yaw * 1e3:.4f} mrad per mouse px, {'DRY RUN' if a.dry else 'live inputs'}; F8 stops", flush=True)
    try:
        while True:
            if f8_pressed() or (a.max_secs and time.time() - t_start > a.max_secs):
                print("stop", flush=True); break
            tick = time.time()
            try:
                st = http.get_json("/api/state"); t_state = max(t_state, time.time() - tick); n_ticks += 1
            except Exception as e:
                inp.release_all(); print(f"no state ({e})", flush=True); time.sleep(1.0); continue
            pose = st.get("pose", {}); status = st.get("status", {}); n_kf = int(status.get("keyframes", 0) or 0)
            if pose.get("source") in (None, "waiting", "error") or str(status.get("state", "")).startswith("waiting"):
                inp.release_all()
                if tick - last_log > 5:
                    print(f"waiting for the capture ({status.get('state', pose.get('source'))})", flush=True); last_log = tick
                time.sleep(0.5); continue
            x, z, yaw = float(pose["x"]), float(pose["z"]), float(pose["yaw"])
            if bumper is not None:
                bumper.pitch = float(pose.get("pitch", 0.0) or 0.0)
            ahead = bumper.clear if (bumper is not None and time.time() - bumper.t < 0.8) else None
            # ---- the wiggle: one small step right, left and back with a look of --wiggle-deg each way (the mapper takes a
            # keyframe per 15 deg of turn), then navigation; again only if the planner still has nothing ten seconds later
            if not seeded:
                # rapid A-D-A-D on the spot, --seed-burst s per tap, --wiggle-taps taps, with a look of --wiggle-deg left then
                # right then back spread over the taps: a shuffle in place, never a walk across the room
                print("wiggle", flush=True); taps = a.wiggle_taps; px_per = math.radians(a.wiggle_deg) / k_yaw / max(1, taps // 4); yaw_marks = {}
                def yaw_now():
                    try:
                        return float(http.get_json("/api/state")["pose"]["yaw"])
                    except Exception:
                        return None
                yaw_marks[0] = yaw_now()
                for i in range(taps):
                    key = "a" if i % 2 == 0 else "d"; inp.hold(key, True)
                    q = i * 4 // taps                                                       # quarter 0: look left, 1-2: look right, 3: look left again (net zero)
                    inp.look(-px_per if q in (0, 3) else px_per, 0); time.sleep(a.seed_burst); inp.hold(key, False)
                    if i == taps // 4 - 1 or i == 3 * taps // 4 - 1:
                        time.sleep(0.4); yaw_marks[q + 1] = yaw_now()                      # let the mapper's yaw catch up, then read it
                    if f8_pressed():
                        break
                inp.release_all(); seeded = True; seeded_at = time.time()
                # the mapper's yaw over the look-left then look-right: the sign of the loop, or no feedback at all
                if yaw_marks.get(1) is not None and yaw_marks.get(3) is not None and yaw_marks.get(0) is not None:
                    d_left = wrap(yaw_marks[1] - yaw_marks[0]); d_right = wrap(yaw_marks[3] - yaw_marks[1]); expect = math.radians(a.wiggle_deg)
                    if a.turn_sign == 0:
                        if d_right > 0.4 * expect and d_left < -0.2 * expect:
                            turn_sign = 1.0
                        elif d_right < -0.4 * expect and d_left > 0.2 * expect:
                            turn_sign = -1.0; print("the mapper's yaw runs the other way: turn sign flipped", flush=True)
                        else:
                            turn_sign = 1.0; print("the mapper's yaw did not follow the wiggle (is the input logger seeing the injected mouse?)", flush=True)
                    print(f"wiggled; mapper yaw moved {math.degrees(d_left):+.1f} deg on the look left and {math.degrees(d_right):+.1f} on the look right (expected -{a.wiggle_deg:.0f}/+{2 * a.wiggle_deg:.0f}); turn sign {turn_sign:+.0f}; {n_kf} keyframes so far, now navigating", flush=True)
                else:
                    print(f"wiggled; {n_kf} keyframes so far, now navigating", flush=True)
            # ---- the planner's state
            if tick - last_nav_poll > 1.0:
                last_nav_poll = tick
                try:
                    got = http.get_nav(nav_ver)
                    if got is not None:
                        nav = got; nav_ver = got["version"]
                except Exception as e:
                    print(f"nav: {e}", flush=True)
            if nav is None:
                inp.release_all()
                if tick - seeded_at > 10.0:
                    seeded = False; seed_t0 = None; continue                                 # nothing yet: wiggle again for another keyframe
                if tick - last_log > 5:
                    print(f"waiting for the planner's first world ({n_kf} keyframes)", flush=True); last_log = tick
                time.sleep(0.5); continue
            hdr = nav["hdr"]; note = hdr.get("note", ""); have_path = note.startswith("path") and len(nav["path"]) >= 2
            if goal is not None and tick - last_goal_post > a.goal_refresh:                 # the planner plans from where she stands now
                http.post_goal(dict(east=goal[0], north=goal[1], from_east=x, from_north=z, from_y=float(pose.get("y", 1.3)))); last_goal_post = tick
            # ---- off the map: the pose has drifted off the known ground (a wall took the odometry), the planner has no start.
            # Head straight for the nearest known cell of the main piece, bumper on, then ask for the plan again
            cells = nav["cells"]; main = (nav["flags"] & 1) > 0
            if main.any():
                dmain = np.hypot(cells[:, 0] - x, cells[:, 2] - z); dmain[~main] = 1e9; jn = int(np.argmin(dmain)); d_known = float(dmain[jn])
            else:
                d_known = 1e9; jn = None
            m_reach = re.search(r"\((\d[\d,]*) cells reachable", note); tiny_start = m_reach is not None and int(m_reach.group(1).replace(",", "")) < a.tiny_start
            off_map = note.startswith("no ground under the player") or (d_known > a.off_map_m and d_known < 1e8) or tiny_start
            if off_map and jn is not None and d_known < 20.0:
                te, tn = float(cells[jn, 0]), float(cells[jn, 2]); want = math.atan2(te - x, tn - z); err = wrap(want - yaw); px = 0.0
                if abs(err) > math.radians(a.deadband_deg) and tick >= turn_until:
                    px = turn_sign * err / k_yaw; left = px
                    while abs(left) > 0.5:
                        step = max(-a.chunk_px, min(a.chunk_px, left)); inp.look(step, 0); left -= step
                    turn_until = tick + a.turn_settle
                going = abs(err) < math.radians(a.go_deg) and tick >= turn_until and tick >= stuck_until
                if bumper is not None:
                    bumper.armed = going
                    if bumper.tripped:
                        bumper.tripped = False; bumper.armed = False; inp.hold("w", False)
                        if not a.dry:
                            inp.look(turn_sign * math.radians(45) / k_yaw, 0); turn_until = tick + a.turn_settle
                        stuck_until = tick + 1.0; going = False
                    elif ahead is not None and ahead < a.slow_m and going:
                        going = (ticks % 2 == 0)
                inp.hold("w", going)
                if d_known < 0.7 and goal is not None and tick - last_goal_post > 1.0:
                    http.post_goal(dict(east=goal[0], north=goal[1], from_east=x, from_north=z, from_y=float(pose.get("y", 1.3)))); goal_set_t = tick; last_goal_post = tick   # back on the map: the plan again
                if tick - last_log > 1.0:
                    print(f"{'cut off' if tiny_start else 'off the map'} at ({x:.1f}, {z:.1f}): nearest main ground {d_known:.1f} m away, heading off {math.degrees(err):+.0f} deg, {'W' if going else '-'}, ahead {('%.1f m' % ahead) if ahead is not None else '?'}", flush=True); last_log = tick
                ticks += 1; time.sleep(max(0.0, 0.1 - (time.time() - tick))); continue
            # ---- goals
            d_goal = math.hypot(goal[0] - x, goal[1] - z) if goal else None
            if goal is not None and d_goal is not None and d_goal < a.reach:
                print(f"reached the goal ({goal[0]:.1f}, {goal[1]:.1f})", flush=True); tried[tuple(goal)] = tick; goal = None; inp.release_all()
            if goal is not None and not have_path and tick - goal_set_t > a.no_path_after:
                print(f"no path to ({goal[0]:.1f}, {goal[1]:.1f}) for {a.no_path_after:.0f} s ({note}); giving it up", flush=True); tried[tuple(goal)] = tick; goal = None; inp.release_all()
            if goal is None:
                best = None; best_score = -1.0
                for r in nav["runs"]:
                    ge, gn, n_ = float(r[0]), float(r[1]), int(r[4]); d = math.hypot(ge - x, gn - z)
                    if d < a.min_goal or n_ < a.min_run or any(math.hypot(ge - te, gn - tn) < 3.0 and tick - t < a.retry_after for (te, tn), t in tried.items()):
                        continue
                    score = n_ / max(d, 5.0)                                                 # big and near: the map grows outward from Mei
                    if score > best_score:
                        best = (ge, gn, n_, d); best_score = score
                if best is None:
                    # nothing on the frontier list: wander to a random known cell of the main piece 6-15 m away, so the map keeps growing
                    cells = nav["cells"]; main = (nav["flags"] & 1) > 0; d = np.hypot(cells[:, 0] - x, cells[:, 2] - z); cand = np.flatnonzero(main & (d > a.wander_min) & (d < a.wander_max))
                    cand = [i for i in cand if not any(math.hypot(cells[i, 0] - te, cells[i, 2] - tn) < 3.0 and tick - t < a.retry_after for (te, tn), t in tried.items())]
                    if not cand:
                        inp.release_all()
                        if tick - last_log > 5:
                            print(f"nowhere to go ({len(nav['runs'])} runs, {len(tried)} tried, {int(main.sum())} known cells)", flush=True); last_log = tick
                        time.sleep(0.5); continue
                    i = int(np.random.default_rng().choice(cand)); best = (float(cells[i, 0]), float(cells[i, 2]), 0, float(d[i])); kind = "wander to"
                else:
                    kind = f"frontier of {best[2]} cells at"
                goal = (best[0], best[1]); goal_set_t = tick; last_goal_post = tick; http.post_goal(dict(east=goal[0], north=goal[1], from_east=x, from_north=z, from_y=float(pose.get("y", 1.3))))
                print(f"goal: {kind} ({goal[0]:.1f}, {goal[1]:.1f}), {best[3]:.1f} m away", flush=True); inp.release_all(); time.sleep(0.2); continue
            if not have_path:
                inp.release_all()
                if tick - last_log > 3:
                    print(f"waiting for a path to ({goal[0]:.1f}, {goal[1]:.1f}): {note or 'planning'}", flush=True); last_log = tick
                time.sleep(0.3); continue
            # ---- following: the path point --lookahead ahead of the nearest one
            P = nav["path"]; d2 = (P[:, 0] - x) ** 2 + (P[:, 2] - z) ** 2; i0 = int(np.argmin(d2)); j = i0
            while j + 1 < len(P) and math.hypot(P[j, 0] - x, P[j, 2] - z) < a.lookahead:
                j += 1
            te, tn = float(P[j, 0]), float(P[j, 2]); want = math.atan2(te - x, tn - z); err = wrap(want - yaw); px = 0.0
            # the turn in one go: the whole heading error as mouse pixels (sent in chunks, no pause), then no more turning
            # until the mapper's yaw has had --turn-settle s to catch up; under --deadband-deg nothing is sent
            if abs(err) > math.radians(a.deadband_deg) and tick >= turn_until:
                px = turn_sign * err / k_yaw; left = px
                while abs(left) > 0.5:
                    step = max(-a.chunk_px, min(a.chunk_px, left)); inp.look(step, 0); left -= step
                turn_until = tick + a.turn_settle
                if abs(err) > math.radians(a.go_deg):
                    inp.hold("w", False)
            going = "w" in inp.held
            if abs(err) < math.radians(a.go_deg):
                going = True
            elif abs(err) > math.radians(a.stop_deg) and tick >= turn_until:
                going = False
            if tick < stuck_until:
                going = False
            if bumper is not None:
                bumper.armed = going
                if bumper.tripped:
                    # the bumper stopped her: a step back so the wall sits at a distance DepthAnything handles, then the goal is
                    # kept through one rebuild (the keyframes just taken put that wall into the ground model); a second trip gives it up
                    print(f"wall ahead: {bumper.clear:.1f} m closing at {bumper.speed:.1f} m/s; stopped", flush=True); bumper.tripped = False; bumper.armed = False; inp.hold("w", False)
                    trips[tuple(goal)] = trips.get(tuple(goal), 0) + 1
                    if trips[tuple(goal)] >= 2:
                        print(f"second wall on the way to ({goal[0]:.1f}, {goal[1]:.1f}); giving it up", flush=True)
                        if not a.dry:
                            inp.look(turn_sign * math.radians(60) / k_yaw, 0); turn_until = time.time() + a.turn_settle
                        tried[tuple(goal)] = tick; goal = None
                    last_move = (None, 0.0); stuck_until = tick + a.rebuild_wait; continue
                if ahead is not None and ahead < a.slow_m and going:
                    going = (ticks % 2 == 0)                                                   # half speed near things: W pulsed at 5 Hz
            inp.hold("w", going)
            # ---- blocked: W held, no progress (a wall the ground model did not know): W off at once, a step back, a turn, another goal
            if going and tick >= turn_until:
                if last_move[0] is None or math.hypot(x - last_move[0][0], z - last_move[0][1]) > a.stuck_m:
                    last_move = ((x, z), tick)
                elif tick - last_move[1] > a.stuck_after:
                    print(f"blocked at ({x:.1f}, {z:.1f}); turning away and giving up ({goal[0]:.1f}, {goal[1]:.1f}); the odometer undoes the motion since {tick - last_move[1]:.1f} s", flush=True)
                    inp.hold("w", False)
                    if not a.no_hints:
                        try:
                            http.post_json("/api/odo/hint", dict(blocked_since=last_move[1]))
                        except Exception as e:
                            print(f"hint failed: {e}", flush=True)
                    if not a.dry:
                        inp.look(turn_sign * math.radians(60) / k_yaw, 0); turn_until = time.time() + a.turn_settle
                    tried[tuple(goal)] = tick; goal = None; last_move = (None, 0.0); stuck_until = tick + 1.0; continue
            elif not going:
                last_move = (None, 0.0)
            if tick - last_log > 1.0:
                print(f"at ({x:.1f}, {z:.1f}) yaw {math.degrees(yaw):.0f}, goal {d_goal:.1f} m, path {len(P)} pts, heading off {math.degrees(err):+.0f} deg, {'W' if going else '-'}{' turn %+d px' % px if abs(px) > 5 else ''}, ahead {('%.1f m' % ahead) if ahead is not None else '?'}{(' closing %.1f m/s' % bumper.speed) if bumper is not None and bumper.speed > 0.5 else ''}{(' bumper %.0f ms' % bumper.ms) if bumper is not None else ''}{(' (' + bumper.err[:50] + ')') if bumper is not None and bumper.err and bumper.n == 0 else ''}; {n_ticks / max(1e-6, tick - t_ticks):.0f} ticks/s, state {1000 * t_state:.0f} ms", flush=True); last_log = tick; n_ticks = 0; t_ticks = tick; t_state = 0.0
            ticks += 1; time.sleep(max(0.0, 0.1 - (time.time() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        inp.release_all(); print("keys released", flush=True)


if __name__ == "__main__":
    main()
