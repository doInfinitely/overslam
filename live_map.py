#!/usr/bin/env python3
"""Map while you walk: the stream pipeline run live, with the browser viewer.

  (WSL)      ./log-input.sh -o /mnt/d/caps/input.jsonl
  (Windows)  py -3.12 live_map.py --map kr4 --maps-dir D:\\maps --from kingsrow3 --log D:\\caps\\input.jsonl
  then open  http://<this pc>:8765/  on any computer on the network.
  In the game: F9 starts the capture, F9 again pauses it, F9 resumes; F10 saves and finishes
  (F10 also opens the game's menu, which is fine once you are done).

What runs, and where:
  capture      the screen at --fps (6) -> maps/<map>/stream/ (the cartographer's --save-stream layout)
  orientation  yaw and pitch integrated from the mouse log; yaw 0 = where Mei looked at the first
               frame; the starting pitch from the lean of vertical edges in the first frames,
               nudged by them afterwards
  odometry     a process of its own (capture, input tail, floor odometer: nothing else runs in
               it): each new frame against the previous one through the floor homography
               (floor_odometry.Odometer); the keys gate it and the 5.5 m/s key-log step is the
               fallback when the floor gives no answer
  keyframes    every --kf-dist m or --kf-turn deg: f00.jpg + depth.npz (DepthAnything on the GPU)
               in the burst layout, written by a process of its own so the odometry never waits
               for the model; burst_poses.npy appended here
  relocalizer  a process of its own: about once a second the frame is matched against the
               stereo landmarks of the keyframes around it, and where they say Mei stands,
               against the odometry, goes to the viewer (the purple marker and arrow) and
               into odometry.json ("reloc"); nothing is corrected yet
  planes       a worker PROCESS: per keyframe, stereo against the previous --span keyframes and
               plane_model.burst_planes (about 15-40 s each; a backlog builds while walking and
               drains while standing), then the merge (veto, floaters, merge) over everything
               done so far -> planes_world.npz, at most every --build-every seconds
  viewer       map_server.py on --port with the live pose, path and frame

Start and stop from inside the game: launch it, switch to the game, tap F9 to start the
capture (the server and the input tail are already up), F9 to pause and resume, F10 to
save and finish.  Nothing of the desktop gets recorded.  --no-wait starts at once.  Stand
still while paused: the odometry picks up from the last pose when the capture resumes.

Spare machines: planes_remote.py on any box that can reach this server pulls keyframes,
runs the same stereo + plane work and posts the results back; the local worker then
only merges.  zanbatou (16 cores) turns the backlog into about one keyframe a second.

Replay, for testing without the game:
  live_map.py --map kr3_live --maps-dir D:\\maps --from kingsrow3 --source D:\\maps\\kingsrow3\\stream --log D:\\caps\\input3.jsonl

At the end the map holds what stream_map.py would have written (frames/, burst_poses.npy,
odometry.json, floor_speed.json, masks.npz, calibration.json), so stereo_points / fit_bundle /
fit_walk / plane_model refine it offline as usual.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import threading
import time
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
from floor_odometry import Odometer, integrate_keys
from floor_speed import pitch_from_verticals

RE_MOUSE = re.compile(r'"t_wall_ns":(\d+),"type":"mouse_move","dx":(-?\d+),"dy":(-?\d+)')
RE_KEY = re.compile(r'"t_wall_ns":(\d+),"type":"key","event":"(down|up)","vk":\d+,"name":"([^"]*)".*?"repeat":(true|false)')
MOVE_KEYS = ("W", "A", "S", "D")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def atomic_save(path: Path, arr, tries=40):
    """np.save to a temp file, then swap it in.  On Windows the swap fails while a reader holds
    the file open (the planes worker loading the poses, the map server serving them), so it is
    retried for a couple of seconds; as a last resort the file is written in place."""
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    for _ in range(tries):
        try:
            os.replace(tmp, path); return True
        except OSError:
            time.sleep(0.05)
    try:
        np.save(path, arr); tmp.unlink(missing_ok=True)
    except Exception:
        pass
    return False


def boost_thread(level):
    """Windows: raise the calling thread's priority, so the odometer gets a core ahead of the
    game's threads when they compete (the game stays at normal priority; one thread of ours
    taking precedence costs it little)."""
    if os.name != "nt" or level == "normal":
        return False
    try:
        import ctypes
        k = ctypes.windll.kernel32
        return bool(k.SetThreadPriority(k.GetCurrentThread(), {"above": 1, "high": 2}[level]))
    except Exception:
        return False


# ----------------------------------------------------------------------------- the input log
class InputTail:
    """Tails the input logger's jsonl: cumulative mouse deltas by time, key hold times, the stop key."""

    def __init__(self, path, from_start=False, hotkeys=("F9", "F10")):
        self.f = open(path, "r", encoding="utf-8", errors="replace")
        if not from_start:
            self.f.seek(0, 2)
        self.hot = {k: 0 for k in hotkeys}             # presses seen of each hotkey
        self.lock = threading.Lock()
        self.mt = np.zeros(1 << 16, np.int64); self.mcx = np.zeros(1 << 16, np.int64); self.mcy = np.zeros(1 << 16, np.int64); self.mn = 0
        self.keys = []                      # (t_ns, name, down)
        self.n_key_seen = 0
        self._ki = 0; self._kst = {k: False for k in MOVE_KEYS}; self._kt = None
        self._carry = ""
        self.plock = threading.Lock()

    def pump(self, max_bytes=32 << 20):
        """Read what arrived since the last call (at most max_bytes; call again for more)."""
        with self.plock:
            return self._pump(max_bytes)

    def pump_all(self):
        n = 0
        while self.pump():
            n += 1
        return n

    def _pump(self, max_bytes):
        chunk = self.f.read(max_bytes)
        if not chunk:
            return 0
        text = self._carry + chunk
        lines = text.split("\n")
        self._carry = lines.pop()           # possibly incomplete last line
        ts, dxs, dys, keys = [], [], [], []
        for line in lines:
            if '"mouse_move"' in line:
                m = RE_MOUSE.search(line)
                if m:
                    ts.append(int(m.group(1))); dxs.append(int(m.group(2))); dys.append(int(m.group(3)))
            elif '"type":"key"' in line:
                m = RE_KEY.search(line)
                if m and m.group(4) == "false":
                    name = m.group(3); down = m.group(2) == "down"
                    if name in MOVE_KEYS:
                        keys.append((int(m.group(1)), name, down))
                    elif name in self.hot and down:
                        self.hot[name] += 1
        with self.lock:
            n = len(ts)
            if n:
                need = self.mn + n
                if need > len(self.mt):
                    cap = max(need, 2 * len(self.mt))
                    for name in ("mt", "mcx", "mcy"):
                        a = getattr(self, name); b = np.zeros(cap, np.int64); b[:self.mn] = a[:self.mn]; setattr(self, name, b)
                cx0 = self.mcx[self.mn - 1] if self.mn else 0; cy0 = self.mcy[self.mn - 1] if self.mn else 0
                self.mt[self.mn:need] = ts
                self.mcx[self.mn:need] = cx0 + np.cumsum(dxs); self.mcy[self.mn:need] = cy0 + np.cumsum(dys)
                self.mn = need
            if keys:
                self.keys.extend(keys); self.n_key_seen += len(keys)
        return len(lines)

    def mouse_at(self, t_ns):
        """Cumulative (dx, dy) counts up to time t."""
        with self.lock:
            i = int(np.searchsorted(self.mt[:self.mn], int(t_ns), side="right"))
            if i == 0:
                return 0, 0
            return int(self.mcx[i - 1]), int(self.mcy[i - 1])

    def latest_t(self):
        with self.lock:
            return int(self.mt[self.mn - 1]) if self.mn else None

    def hold_times(self, t0, t1):
        """Seconds each move key was held inside [t0, t1], plus "F" and "L": seconds walked along
        forward and right with the game's normalised diagonal (see integrate_keys), and "T": seconds
        of requested motion.  Calls must come with t0 non-decreasing."""
        with self.lock:
            keys = self.keys
            i = self._ki; st = dict(self._kst)
            if self._kt is None or t0 < self._kt:        # (re)start from the beginning
                i = 0; st = {k: False for k in MOVE_KEYS}
            while i < len(keys) and keys[i][0] <= t0:
                st[keys[i][1]] = keys[i][2]; i += 1
            self._ki, self._kst, self._kt = i, dict(st), t0
            tot, F, L, T, _ = integrate_keys(keys, i, st, t0, t1)
            tot["F"] = F; tot["L"] = L; tot["T"] = T
            return tot


# ----------------------------------------------------------------------------- frame sources
class ScreenSource(threading.Thread):
    """Grabs the screen at fps, saves stream/sNNNNNN.jpg + stream.jsonl, queues (i, t_ns, bgr)."""

    def __init__(self, out_dir: Path, q, fps=6.0, width=1280, jpeg_q=85, min_free_gb=10.0):
        super().__init__(daemon=True, name="screen")
        self.out_dir = Path(out_dir); self.q = q; self.fps = fps; self.width = width; self.jpeg_q = jpeg_q
        self.stop_evt = threading.Event(); self.pause_evt = threading.Event(); self.n = 0; self.done = False
        self.min_free_gb = min_free_gb; self.disk_low = False; self._t_disk = 0.0; self.n_unsaved = 0

    def run(self):
        import mss
        self.out_dir.mkdir(parents=True, exist_ok=True)
        idx = open(self.out_dir / "stream.jsonl", "a")
        factory = getattr(mss, "MSS", None) or mss.mss
        with factory() as sct:
            mon = sct.monitors[1]
            period = 1.0 / max(self.fps, 0.1); nxt = time.time()
            while not self.stop_evt.is_set():
                if self.pause_evt.is_set():
                    time.sleep(0.05); nxt = time.time(); continue
                now = time.time()
                if now < nxt:
                    time.sleep(min(0.01, nxt - now)); continue
                nxt += period
                t_a = time.time()
                shot = sct.grab(mon)
                t_ns = int((t_a + time.time()) * 0.5e9)
                img = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                h = int(round(img.shape[0] * self.width / img.shape[1]))
                img = cv2.resize(img, (self.width, h), interpolation=cv2.INTER_AREA)
                if time.time() - self._t_disk > 5.0:        # a mapper left running fills a drive at ~5 GB/h: stop saving frames before it does
                    self._t_disk = time.time()
                    free_gb = shutil.disk_usage(self.out_dir).free / 1e9
                    if free_gb < self.min_free_gb and not self.disk_low:
                        self.disk_low = True
                        print(f"\nonly {free_gb:.1f} GB free on {self.out_dir.drive or self.out_dir}: stream frames are no longer saved "
                              f"(the odometry and the keyframes continue; --min-free-gb sets the floor)", flush=True)
                    elif free_gb >= self.min_free_gb + 2.0 and self.disk_low:
                        self.disk_low = False; print(f"\n{free_gb:.1f} GB free again: stream frames are saved again", flush=True)
                name = f"s{self.n:06d}.jpg"
                if self.disk_low:
                    self.n_unsaved += 1
                else:
                    cv2.imwrite(str(self.out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
                    idx.write(json.dumps({"i": self.n, "t_wall_ns": t_ns, "file": name}) + "\n"); idx.flush()
                try:
                    self.q.put_nowait((self.n, t_ns, img))
                except queue.Full:
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
                    self.q.put_nowait((self.n, t_ns, img))
                self.n += 1
        idx.close(); self.done = True


class StreamSource(threading.Thread):
    """Reads a stream.jsonl (a recorded one, or one the cartographer is writing) and queues its frames.
    speed 0 = as fast as the consumer takes them, 1 = real time."""

    def __init__(self, src_dir: Path, q, speed=0.0, tail=False, max_frames=None, skip=1, start=0):
        super().__init__(daemon=True, name="stream")
        self.src = Path(src_dir); self.q = q; self.speed = speed; self.tail = tail; self.max_frames = max_frames; self.skip = max(1, int(skip)); self.start_at = int(start)      # (not "start": that is Thread.start)
        self.stop_evt = threading.Event(); self.n = 0; self.done = False

    def run(self):
        f = open(self.src / "stream.jsonl", "r")
        if self.tail:
            f.seek(0, 2)
        t_first = None; wall0 = None; idle = 0
        while not self.stop_evt.is_set():
            line = f.readline()
            if not line:
                if self.tail and idle < 600:
                    idle += 1; time.sleep(0.1); continue
                break
            idle = 0
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(e.get("i", self.n)) < self.start_at or int(e.get("i", self.n)) % self.skip:
                continue
            img = cv2.imread(str(self.src / e["file"]))
            if img is None:
                continue
            t_ns = int(e["t_wall_ns"])
            if self.speed > 0:
                if t_first is None:
                    t_first, wall0 = t_ns, time.time()
                due = wall0 + (t_ns - t_first) * 1e-9 / self.speed
                while time.time() < due and not self.stop_evt.is_set():
                    time.sleep(0.005)
            while not self.stop_evt.is_set():
                try:
                    self.q.put((int(e.get("i", self.n)), t_ns, img), timeout=0.2); break     # the stream's own frame number
                except queue.Full:
                    pass
            self.n += 1
            if self.max_frames and self.n >= self.max_frames:
                break
        self.done = True


# ----------------------------------------------------------------------------- the planes worker (own process)
def planes_worker(md, cam_h, fov, span, build_every, map_name, in_q, out_q):
    """The local worker process.  Messages from the main process: ("job", k) do the stereo
    and planes of keyframe k here; ("remote_done", k) a remote worker did it; None finish.
    Whenever something is new and the last merge is old enough, the whole merge (veto,
    floaters, merge) runs over everything done -> planes_world.npz."""
    import plane_model as PM
    import planes_work as PW
    md = Path(md)
    kw = PW.KeyframeWorker(md, cam_h, fov, span, cv_threads=max(1, (os.cpu_count() or 4) // 2))
    done = []; dirty = False; last_build = 0.0; build_s = 0.0; finishing = False
    out_q.put(("hello", os.getpid()))

    def poses_now():
        for _ in range(20):
            try:
                return np.load(md / "burst_poses.npy").astype(np.float64)
            except Exception:
                time.sleep(0.1)
        return None

    def build():
        nonlocal dirty, last_build, build_s
        poses = poses_now()
        if poses is None or not done:
            return
        ks = [k for k in sorted(set(done)) if k < len(poses)]
        t0 = time.time()
        try:
            world = PM.build_world(md, ks, poses, None, kw.pm_args, log=lambda s_: None)      # depth scales from the keyframes' own stereo hints
        except Exception as e:
            out_q.put(("error", -1, f"build: {e!r}")); dirty = False; last_build = time.time(); return
        if world is not None:
            tmp = md / "planes_world.tmp.npz"
            np.savez_compressed(tmp, **world); os.replace(tmp, md / "planes_world.npz")
        build_s = time.time() - t0; last_build = time.time(); dirty = False
        out_q.put(("built", len(ks), int(len(world["quads"])) if world is not None else 0,
                   int(len(world["surfaces"])) if world is not None else 0, build_s))

    while True:
        try:
            item = in_q.get(timeout=0.5)
        except queue.Empty:
            item = "idle"
        if item is None:
            finishing = True
        elif item == "idle":
            pass
        elif item[0] == "remote_done":
            done.append(int(item[1])); dirty = True
        elif item[0] == "job":
            k = int(item[1])
            try:
                poses = poses_now()
                if poses is None:
                    raise RuntimeError("no poses on disk yet")
                r = kw.run(k, poses)
                done.append(k); dirty = True
                out_q.put(("done", k, r["n_planes"], r["n_stereo"], r["seconds"], "local"))
            except Exception as e:
                out_q.put(("error", k, repr(e)))
        pending = in_q.qsize() if hasattr(in_q, "qsize") else 0
        due = dirty and (time.time() - last_build >= max(build_every, 2 * build_s))
        if dirty and (finishing or due or (item == "idle" and time.time() - last_build >= 3.0)):
            try:
                if not (pending and not due and not finishing):
                    build()
            except Exception as e:
                out_q.put(("error", -1, repr(e)))
        if finishing and in_q.empty() and not dirty:
            out_q.put(("finished",)); break


# ----------------------------------------------------------------------------- the keyframe writer (own process)
def keyframe_worker(md, use_da, in_q, out_q, small_w=480):
    """Own process: writes each keyframe's f00.jpg and depth.npz (DepthAnything on the GPU).
    This was a thread of the mapper: the model's pre- and post-processing and the compressed
    save held the interpreter lock, and the odometry thread stalled for up to a second after
    every keyframe (kr8: 28 of its 35 slow frames came right after one).
    In: (k, jpeg bytes, pose, t_ns); None finishes.  Out: ("kf", k, depth_written, error)."""
    md = Path(md); da = None
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass
    if use_da:
        try:
            import stream_map as SM
            da = SM.DA()
        except Exception as e:
            out_q.put(("nodepth", repr(e)))
    out_q.put(("hello", os.getpid(), da is not None))
    while True:
        item = in_q.get()
        if item is None:
            break
        k, jpg, pose, t_ns = item
        d = md / "frames" / f"burst_{k:04d}"; wrote = False; err = None
        try:
            d.mkdir(exist_ok=True)
            (d / "f00.jpg").write_bytes(jpg)
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            arrs = dict(depth=np.full(bgr.shape[:2], np.nan, np.float16), pose=np.asarray(pose, np.float32), frame_t_ns=np.array([t_ns], np.int64),
                        frame_yaw=np.array([pose[3]], np.float64), frame_pitch=np.array([pose[4]], np.float64))
            if da is not None:
                try:
                    arrs["da_raw"] = da.raw(bgr).astype(np.float16)
                except Exception as e:
                    err = f"DepthAnything failed on keyframe {k}: {e!r}"
            np.savez_compressed(d / "depth.npz", **arrs)
            wrote = "da_raw" in arrs
        except Exception as e:
            err = f"keyframe {k}: writing its files failed: {e!r}"
        out_q.put(("kf", int(k), bool(wrote), err))
    out_q.put(("bye",))


# ----------------------------------------------------------------------------- the depth service (own process)
def depth_worker(in_q, out_q, small_w=480):
    """DepthAnything for the odometry's dense vertical search: ("depth_req", i, jpeg) in, ("fdepth", i, small) out.
    Only the newest pending request is served; the rest are stale by the time they would run."""
    da = None
    try:
        import stream_map as SM
        da = SM.DA()
    except Exception as e:
        out_q.put(("error", -1, f"depth service without DepthAnything: {e!r}"))
    out_q.put(("hello", os.getpid(), da is not None))
    while True:
        item = in_q.get()
        if item is None:
            break
        while True:
            try:
                nxt = in_q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                item = None; break
            item = nxt
        if item is None:
            break
        if da is None:
            continue
        try:
            bgr = cv2.imdecode(np.frombuffer(item[2], np.uint8), cv2.IMREAD_COLOR)
            raw = da.raw(bgr); H0, W0 = raw.shape
            small = cv2.resize(raw.astype(np.float32), (small_w, int(round(H0 * small_w / W0))), interpolation=cv2.INTER_AREA).astype(np.float16)
            out_q.put(("fdepth", int(item[1]), small))
        except Exception as e:
            out_q.put(("error", -1, f"depth for frame {item[1]}: {e!r}"))


# ----------------------------------------------------------------------------- the relocalizer (own process)
def reloc_worker(md, cam_h, fov, in_q, out_q):
    """Own process around relocalize.LandmarkBank.
    In: ("kf", k, pose) keyframe k has stereo points, (re)build its landmarks;
        ("frame", i, t_ns, jpeg, pose) locate this frame from the odometry pose; None finishes.
    Out: ("bank", k, n_landmarks, total, n_keyframes), ("reloc", i, t_ns, pose, result), ("error", text).
    Frames that queued up behind a newer one are dropped: only the newest is worth locating."""
    import relocalize as RL
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass
    bank = RL.LandmarkBank(md, cam_h, fov)
    out_q.put(("hello", os.getpid()))
    finishing = False
    while not finishing:
        items = [in_q.get()]
        while True:
            try:
                items.append(in_q.get_nowait())
            except queue.Empty:
                break
        frame = None
        for it in items:
            if it is None:
                finishing = True
            elif it[0] == "kf":
                try:
                    n = bank.add_keyframe(it[1], it[2]); out_q.put(("bank", int(it[1]), int(n), bank.total(), len(bank.kf)))
                except Exception as e:
                    out_q.put(("error", f"landmarks of keyframe {it[1]}: {e!r}"))
            elif it[0] == "frame":
                frame = it
        if frame is not None and bank.kf:
            _, i, t_ns, jpg, pose = frame
            try:
                g = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
                r = bank.relocalize(g, pose)
                out_q.put(("reloc", int(i), int(t_ns), [float(v) for v in pose], r))
            except Exception as e:
                out_q.put(("error", f"relocalizing frame {i}: {e!r}"))


# ----------------------------------------------------------------------------- the odometry (own process)
class OdoCore:
    """The odometry alone in its process: the screen capture (or the replay), the input tail
    and the floor odometer.  Nothing else runs here, so no other work of the mapper can hold
    this interpreter's lock while a frame is being measured (with everything in one process,
    kr4 had 58 frames over 0.5 s, 51 of them right after a keyframe).
    To the mapper (out queue): ("rec", t_ns, pose5, source, score, frame, tilt, proc_s) per frame,
    ("kf", jpeg, pose5, t_ns), ("frame", i, t_ns, jpeg, pose5) about once a second, ("pitch",
    grey jpeg, t_ns, mouse dy) for the vertical-edge vote, ("look", yaw, pitch) 10x a second from
    the mouse, ("hot", counts), ("stat", dict) once a second, ("source_done",), ("finished_odo",).
    From the mapper (cmd queue): ("start",), ("pause",), ("resume",), ("stop",), ("pitch0", value, locked)."""

    def __init__(self, args, md, cam_h, k_yaw, k_pitch, out_q, cmd_q):
        self.args = args; self.md = Path(md); self.cam_h = float(cam_h); self.k_yaw = float(k_yaw); self.k_pitch = float(k_pitch)
        self.out = out_q; self.cmd = cmd_q
        self.speed = float(args.speed)
        self.replay = args.source != "screen"
        self.skip_old = (not self.replay) or args.realtime        # live: always take the newest frame
        self.inp = InputTail(args.log, from_start=self.replay, hotkeys=(args.toggle_key, args.save_key))
        self.frames_q = queue.Queue(maxsize=8)
        self.tilt_now = 0.0; self.tilt_hist = []; self.n_tilt = 0
        self.counts = dict(floor=0, keys=0, still=0, blocked=0, resume=0, stairs=0)
        self.pitch0 = math.radians(args.pitch0) if args.pitch0 is not None else 0.0
        self.pitch_locked = args.pitch0 is not None; self.pitch_busy = False
        self.cx0 = self.cy0 = None; self.t_first = None
        self.n_received = 0; self.n_processed = 0; self.t_latest = None
        self.stopping = False; self.started = False; self.said_done = False
        self.last_kf_pose = None; self.n_kf = 0
        self.odo = None; self.Wo = args.odo_width
        self.odo_times = []; self.timing = []; self.t_stall_said = 0.0; self.last_dt = 0.0; self.errors = 0
        self.frame_every = 1.0; self.t_frame_sent = 0.0; self.t_stat = 0.0; self.hot_seen = dict(self.inp.hot)
        self.resumed = False; self.last_proc = 0.0
        self.trk = None; self.vo_n = 0                   # tracked corners for the direction of motion (motion_direction)
        self.stairs_t = None; self.stairs_t_time = 0.0; self.last_slope = None; self.last_key_len = 0.0; self.recent_steps = []   # stairs mode state
        self.ring = []; self.fdepth_pending = []; self.fdepth_lock = threading.Lock(); self.dense_ab = None; self.dense_ab_t = 0.0   # dense vertical search
        self.dense_last = None; self.dense_n = 0; self.depth_ready = False
        a = args
        if self.replay:
            self.source = StreamSource(Path(a.source), self.frames_q, speed=(1.0 if a.realtime else a.replay_speed), tail=a.tail, max_frames=a.max_frames, skip=a.replay_skip, start=a.start_frame)
        else:
            self.source = ScreenSource(self.md / "stream", self.frames_q, fps=a.fps, width=a.width, min_free_gb=a.min_free_gb)
        orig_put = self.frames_q.put                   # count arrivals (only when the frame went in)
        def counted_put(item, *aa, **kw):
            r = orig_put(item, *aa, **kw); self.n_received += 1; self.t_latest = item[1]; return r
        self.frames_q.put = counted_put
        orig_put_nowait = self.frames_q.put_nowait
        def counted_put_nowait(item):
            r = orig_put_nowait(item); self.n_received += 1; self.t_latest = item[1]; return r
        self.frames_q.put_nowait = counted_put_nowait

    def send_pitch(self, g1280, t_ns):
        """A frame for the mapper's vertical-edge pitch vote, with the mouse's vertical count."""
        ok, buf = cv2.imencode(".jpg", g1280, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            cx, cy = self.inp.mouse_at(t_ns)
            self.pitch_busy = True
            self.out.put(("pitch", buf.tobytes(), int(t_ns), int(cy - (self.cy0 or 0))))

    def stat(self):
        return dict(counts=dict(self.counts), odometer=self.odometer_text(), last_dt=round(self.last_dt, 2), n_received=self.n_received,
                    n_processed=self.n_processed, tilt_deg=math.degrees(self.tilt_now), errors=self.errors, n_kf=self.n_kf, started=self.started, vo_n=self.vo_n, dense_n=self.dense_n)

    # ---- the dense vertical search: the whole frame says how far the camera rose
    def dense_vertical(self, i, da):
        """Depth for frame i arrived (DepthAnything, scaled by the floor): warp frame i-1 into frame i
        through that depth for a range of vertical steps, with the horizontal step as measured, and
        take the vertical step whose warp agrees best over the whole textured frame (tile NCC
        consensus, as the floor odometer scores its band).  Walls, bannisters and the far room all
        shift together when the camera rises, so this does not need any corner to survive.
        Returns (dy, margin over dy = 0, tiles) or None."""
        fr = {f["i"]: f for f in self.ring}
        T = fr.get(i); S = fr.get(i - 1) if T is not None else None
        self.dense_why = getattr(self, "dense_why", {})
        def why(w):
            self.dense_why[w] = self.dense_why.get(w, 0) + 1
        if T is None or S is None or not T["moving"] or self.odo is None:
            why("frame pair gone" if T is None or S is None else "not moving"); return None
        if abs(math.degrees(wrap(T["yaw"] - S["yaw"]))) > 8.0:
            why("turning"); return None
        K = self.odo.K; Ki = np.linalg.inv(K); Ho, Wo = T["g"].shape
        if da.shape != (Ho, Wo):
            da = cv2.resize(da, (Wo, Ho), interpolation=cv2.INTER_AREA)
        fit = G.fit_floor_disparity(da, K, cam_h=self.cam_h, step=4, pitch=float(T["pitch"]), min_pts=150)
        if fit is not None and fit["frac"] >= 0.4 and fit["n"] >= 300:
            self.dense_ab = (fit["a"], fit["b"]); self.dense_ab_t = T["t"]
        if self.dense_ab is None or T["t"] - self.dense_ab_t > 8.0:
            why("no floor scale"); return None                       # no trustworthy scale within the last 8 s
        z = G.da_to_metric(da, self.dense_ab[0], self.dense_ab[1], d_min=0.5, d_max=40.0)
        vv, uu = np.mgrid[0:Ho, 0:Wo]
        rays = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float64) @ Ki.T          # pixel rays of the target
        zf = z.reshape(-1); okz = np.isfinite(zf)
        xc = rays * np.where(okz, zf, 1.0)[:, None]                  # target-camera points
        # world points for dy = 0: X = C_T0 + xc @ R_T ; in the source camera: x_s = R_S (X - C_S)
        C_S = S["C"]; C_T0 = np.array([T["C"][0], S["C"][1], T["C"][2]])     # the target with the source's height: dy is what we search
        Xw = C_T0 + xc @ T["R"]
        xs0 = (Xw - C_S) @ S["R"].T
        ey = S["R"][:, 1]                                              # a world rise of dy moves every point by dy * ey in the source camera
        hp_T = T["hp"]; hp_S = S["hp"]
        frows = np.asarray(self.odo.floor_rows(float(T["pitch"]))).reshape(-1)
        walls = self.odo.valid & ~np.broadcast_to(frows[:, None], (Ho, Wo))
        valid = walls.astype(np.float32)                              # the walls carry the vertical cue; the floor's depth errors would fake one
        def score(dy):
            xs = xs0 + dy * ey
            zs = xs[:, 2]; good = okz & (zs > 0.3)
            u = np.where(good, xs[:, 0] / np.where(good, zs, 1.0) * K[0, 0] + K[0, 2], -1.0); v = np.where(good, xs[:, 1] / np.where(good, zs, 1.0) * K[1, 1] + K[1, 2], -1.0)
            mx = u.reshape(Ho, Wo).astype(np.float32); my = v.reshape(Ho, Wo).astype(np.float32)
            warped = cv2.remap(hp_S, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
            w = valid * np.isfinite(warped) * good.reshape(Ho, Wo)
            ncc, ok = self.odo._tiles(hp_T, np.nan_to_num(warped), w)
            return self.odo._consensus(ncc, ok), int(ok.sum())
        coarse = np.arange(-0.9, 0.91, 0.1); sc = [score(d) for d in coarse]
        vals = np.array([v for v, _ in sc]); n_tiles = max(n for _, n in sc)
        if not np.isfinite(vals).any() or n_tiles < 20:
            why("too few wall tiles"); return None
        why("answer")
        j = int(np.nanargmax(vals)); s0 = vals[len(coarse) // 2]
        fine = np.arange(coarse[j] - 0.1, coarse[j] + 0.101, 0.02); sf = [score(d)[0] for d in fine]
        jf = int(np.nanargmax(sf)); best = float(fine[jf]); sb = float(sf[jf])
        side = [vals[k] for k in (j - 3, j + 3) if 0 <= k < len(vals) and np.isfinite(vals[k])]       # the consensus 0.3 m either side of the peak
        sharp = float(sb - max(side)) if side else 0.0
        return best, float(sb - s0) if np.isfinite(s0) else 0.0, n_tiles, sharp

    # ---- the direction of motion from the view (the floor odometry cannot see stairs)
    def motion_direction(self, g, R, step_h, kdir, hgt, reset=False):
        """Corners tracked since a reference frame give the direction Mei moved from it.  With
        the rotation of both frames known from the mouse, every tracked point says the
        translation is perpendicular to d_ref x d_now (the plane of its two rays, weighted by
        its parallax); the direction is the common perpendicular (RANSAC over pairs, then the
        least-squares refine) and its sign follows the key log (kdir, seconds walked along
        forward/right since the reference) or, failing that, the accumulated step.  The
        reference moves on after 1.5 m, when the tracks thin out, or when the chain breaks.
        Returns None or dict(n agreeing points, out outlier share, t unit direction (x, y, z),
        slope = t_y / |t_h|, hgt = height at the reference + distance walked x slope)."""
        Ho, Wo = g.shape; K = self.odo.K; Ki = self.odo.Ki if hasattr(self.odo, "Ki") else np.linalg.inv(K)
        out = None; trk = self.trk
        if trk is not None and not reset:
            Hrot = K @ (R @ trk["R"].T) @ Ki                 # where the turn alone puts each point
            guess = cv2.perspectiveTransform(trk["pts"].astype(np.float64), Hrot).astype(np.float32)
            p1, st, err = cv2.calcOpticalFlowPyrLK(trk["g"], g, trk["pts"], guess, winSize=(25, 25), maxLevel=4, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                                                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            keep = np.zeros(len(trk["pts"]), bool)
            if p1 is not None:
                u1 = p1.reshape(-1, 2)
                keep = (st.ravel() == 1) & (err.ravel() < 30) & (u1[:, 0] > 2) & (u1[:, 0] < Wo - 3) & (u1[:, 1] > 2) & (u1[:, 1] < Ho - 3)
            if keep.sum() < 20:
                trk = None
            else:
                trk["pts"] = p1[keep]; trk["ref"] = trk["ref"][keep]; trk["g"] = g; trk["R"] = R
                trk["k"] = trk["k"] + np.asarray(kdir, np.float64)
                trk["b"] = trk["k"] * self.speed                      # the key log's own path since the reference: reliable where the floor is not (stairs)
                base = float(np.hypot(*trk["b"]))
                if base >= (0.3 if self.stairs_t is not None else 0.5):   # enough baseline for the parallax to mean something
                    u0 = trk["ref"].reshape(-1, 2).astype(np.float64); u1 = trk["pts"].reshape(-1, 2).astype(np.float64)
                    d0 = (np.c_[u0, np.ones(len(u0))] @ Ki.T); d0 /= np.linalg.norm(d0, axis=1, keepdims=True); d0 = d0 @ trk["R_ref"]
                    d1 = (np.c_[u1, np.ones(len(u1))] @ Ki.T); d1 /= np.linalg.norm(d1, axis=1, keepdims=True); d1 = d1 @ R
                    n = np.cross(d0, d1)                              # |n| = sin(parallax): far points weigh little by themselves
                    nn = np.linalg.norm(n, axis=1); ok = nn > math.sin(math.radians(0.5))
                    if ok.sum() >= 10:
                        n = n[ok]; thr = math.sin(math.radians(0.25))  # an angular error of a quarter degree in the rays
                        rng = np.random.default_rng(len(n)); best_t = None; best_n = 0
                        for _ in range(80):
                            i, j = rng.choice(len(n), 2, replace=False)
                            t = np.cross(n[i], n[j]); tn = np.linalg.norm(t)
                            if tn < 1e-9:
                                continue
                            t /= tn; cnt = int((np.abs(n @ t) < thr).sum())
                            if cnt > best_n:
                                best_n, best_t = cnt, t
                        if best_t is not None and best_n >= 12:
                            inl = np.abs(n @ best_t) < thr
                            w, v = np.linalg.eigh(n[inl].T @ n[inl]); t = v[:, 0]
                            if t[0] * trk["k"][0] + t[2] * trk["k"][1] < 0:                     # the keys say which way is forward
                                t = -t
                            th = math.hypot(t[0], t[2])
                            if th > 0.77:                              # a climb under 40 degrees: steeper is a drop, a lift or a wrong answer
                                slope = float(t[1] / th)
                                out = dict(n=int(inl.sum()), out=float(1.0 - inl.sum() / len(n)), t=t.copy(), slope=slope, hgt=float(trk["hgt_ref"] + base * slope))
                if base > 1.5:
                    trk = None                                         # long enough: start a new reference here
        if trk is None:                                                # a new reference frame: fresh corners
            mask = self.odo.valid.astype(np.uint8) * 255
            pts = cv2.goodFeaturesToTrack(g, maxCorners=300, qualityLevel=0.01, minDistance=9, mask=mask)
            if pts is not None and len(pts) >= 30:
                trk = dict(pts=pts.astype(np.float32), ref=pts.astype(np.float32).copy(), g=g, R=R, R_ref=R, b=np.zeros(2), k=np.zeros(2), hgt_ref=float(out["hgt"] if out else hgt))
        self.trk = trk
        return out

    def command_thread(self):
        while True:
            m = self.cmd.get()
            if m is None or m[0] == "stop":
                self.stopping = True
                if not self.started:
                    self.started = True; self.source.done = True
                if hasattr(self.source, "pause_evt"):
                    self.source.pause_evt.clear()
                self.source.stop_evt.set()
            elif m[0] == "start":
                if not self.started:
                    self.source.start(); self.started = True
            elif m[0] == "pause":
                if hasattr(self.source, "pause_evt"):
                    self.source.pause_evt.set()
            elif m[0] == "resume":
                self.resumed = True                              # the next frame starts a new chain
                if hasattr(self.source, "pause_evt"):
                    self.source.pause_evt.clear()
            elif m[0] == "pitch0":
                self.pitch0 = float(m[1]); self.pitch_locked = bool(m[2]); self.pitch_busy = False
            elif m[0] == "fdepth":
                with self.fdepth_lock:
                    self.fdepth_pending.append((int(m[1]), np.asarray(m[2], np.float32)))
            elif m[0] == "depth_ready":
                self.depth_ready = True

    def pump_thread(self):
        """Tails the input log between frames too (hotkeys while paused, the heading between frames)."""
        while not (self.stopping and self.source.done):
            time.sleep(0.1)
            try:
                self.inp.pump()
            except Exception:
                self.errors += 1
            if self.inp.hot != self.hot_seen:
                self.hot_seen = dict(self.inp.hot); self.out.put(("hot", dict(self.hot_seen)))
            if self.cx0 is not None:
                t = self.t_latest if self.replay else self.inp.latest_t()
                if t is not None:
                    try:
                        yaw, pitch = self.orientation(t); self.out.put(("look", float(yaw), float(pitch)))
                    except Exception:
                        pass
            if self.started and self.source.done and not self.said_done:
                self.said_done = True; self.out.put(("source_done",))

    def run(self):
        self.out.put(("hello", os.getpid()))
        if self.replay:
            t_p = time.time(); self.inp.pump_all()
            print(f"  input log read: {self.inp.mn:,} mouse events, {len(self.inp.keys)} move-key events ({time.time() - t_p:.0f}s)", flush=True)
        threading.Thread(target=self.command_thread, daemon=True, name="commands").start()
        threading.Thread(target=self.pump_thread, daemon=True, name="input").start()
        if self.replay and self.args.motion_height and not self.args.no_da:
            t_w = time.time()                                        # the depth service loads its model in a few seconds: do not let the walk run ahead of it
            while not self.depth_ready and time.time() - t_w < 90:
                time.sleep(0.1)
        if self.replay or self.args.no_wait:
            self.source.start(); self.started = True
        try:
            self.odometry_loop()
        except Exception as e:
            self.errors += 1
            print(f"odometry process failed: {e!r}", flush=True)
            self.out.put(("stat", self.stat())); self.out.put(("finished_odo",))
        if self.args.motion_height:
            print(f"  dense vertical: {dict(getattr(self, 'dense_why', {}))}", flush=True)

    def orientation(self, t_ns):
        cx, cy = self.inp.mouse_at(t_ns)
        if self.cx0 is None:
            self.cx0, self.cy0 = cx, cy
        yaw = (self.k_yaw * (cx - self.cx0)) % (2 * math.pi)
        pitch = float(np.clip(-self.k_pitch * (cy - self.cy0) + self.pitch0, math.radians(-89), math.radians(89)))
        return yaw, pitch

    def setup_odometry(self, bgr):
        H0, W0 = bgr.shape[:2]
        Wo = self.Wo; Ho = int(round(H0 * Wo / W0))
        K = G.intrinsics(G.focal_from_fov(self.args.fov, Wo), Wo, Ho)
        masks = G.load_screen_masks(self.md / "masks.npz", (Ho, Wo))
        masked = np.zeros((Ho, Wo), bool) if masks is None else masks["any"].copy()
        masked[int(0.68 * Ho):int(0.76 * Ho), int(0.44 * Wo):int(0.56 * Wo)] = True
        valid = ~Odometer.widen_mask(masked, int(round(self.args.gun_grow * Wo / 1280)))
        # measured at the reference height and scaled, like stream_map.py: which floor rows take
        # part depends on the height, and the offline odometry was tuned at 1.6 m
        self.odo_h0 = G.CAMERA_H_DEFAULT
        self.odo = Odometer(K, self.odo_h0, valid, tile=max(16, int(round(24 * Wo / 640))))
        self.odo_scale = self.cam_h / self.odo_h0
        self.Ho = Ho
        if masks is None:
            print("warning: no masks.npz (HUD/weapon); the odometry will be worse - run make_masks.py on an earlier map and --from it", flush=True)

    def measure_step(self, g0, g1, yaw0, pitch0, yaw1, pitch1, fr, lr, zero_test=False, fast=False):
        """Odometer.step, cheaper, over the window the keys predict.  Straight (W/S only): a
        forward sweep at 6 cm, then 1 cm around the best.  Strafing: a joint grid at 15 cm, then
        each axis at 3 cm around the best (coordinate descent from scratch got strafes badly
        wrong; from the joint grid's best it is fine) - about 100 warps, where the old joint
        grid took 200 and stalled the live odometer for a second per strafing frame.  fast (the
        odometer is behind the capture): 10 / 2 cm straight, 20 / 5 cm strafing.  Ranges and
        results are in the odometer's reference height."""
        odo = self.odo
        P = odo.pair(g0, g1, yaw0, pitch0, yaw1, pitch1, tilt=self.tilt_now)
        if P["floor"].sum() < 4 * odo.tile * odo.tile:
            return None
        lateral = lr[1] > lr[0]
        bf, bl, best = 0.0, 0.0, -np.inf

        def grid(fs, ls):
            nonlocal bf, bl, best
            for f in fs:
                for l in ls:
                    sc = odo.score(P, f, l)
                    if np.isfinite(sc) and sc > best:
                        bf, bl, best = float(f), float(l), float(sc)

        if not lateral:
            c, f_ = (0.1, 0.02) if fast else (0.06, 0.01)
            grid(np.arange(fr[0], fr[1] + 1e-9, c), [0.0])
            if not np.isfinite(best):
                return None
            grid(np.arange(bf - c, bf + c + 1e-9, f_), [0.0])
        else:
            c, f_ = (0.2, 0.05) if fast else (0.15, 0.03)
            grid(np.arange(fr[0], fr[1] + 1e-9, c), np.arange(lr[0], lr[1] + 1e-9, c))
            if not np.isfinite(best):
                return None
            grid(np.arange(bf - c, bf + c + 1e-9, f_), [bl])
            grid([bf], np.arange(bl - c, bl + c + 1e-9, f_))
        if zero_test and not (fr[0] <= 0.0 <= fr[1] and lr[0] <= 0.0 <= lr[1]):
            s0 = odo.score(P, 0.0, 0.0)                               # pressed against something: no motion wins
            if np.isfinite(s0) and s0 > best:
                best, bf, bl = float(s0), 0.0, 0.0
        return dict(fwd=bf, lat=bl, score=best)

    def next_frame(self, item, prev_t):
        """Live, with newer frames already queued behind `item`: skip forward, but only as far
        as the floor can still measure the step (two capture periods, under 2 m); more than
        floor_max_dt behind, jump to the newest frame and let the key log bridge the gap.
        Returns the frame to process and how many frames are still waiting after it."""
        q = self.frames_q
        with q.mutex:
            newer = list(q.queue)
        if not newer:
            return item, 0
        if prev_t is None or (newer[-1][1] - prev_t) * 1e-9 > self.args.floor_max_dt:
            take = len(newer)
        else:
            limit = 2.2 / max(self.args.fps, 1.0); take = 0
            for j, it in enumerate(newer):
                if (it[1] - prev_t) * 1e-9 <= limit:
                    take = j + 1
                else:
                    break
        for _ in range(take):
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
        return item, len(newer) - take

    def odometry_loop(self):
        """Frame by frame: the step from the previous frame through the floor homography, the key log
        as the fallback; every record goes to the mapper, keyframes and the newest view as JPEGs."""
        boost_thread(self.args.odo_priority if not self.replay else "normal")
        prev = None                                  # (t_ns, gray640, idx)
        pos = np.zeros(2); hgt = 0.0; n_since_vote = 0
        while True:
            try:
                item = self.frames_q.get(timeout=0.2)
            except queue.Empty:
                if self.stopping and (self.source.done or self.frames_q.empty()):
                    if self.frames_q.empty():
                        break
                continue
            behind = 0
            if self.skip_old:                        # live: behind the capture? skip forward (next_frame)
                item, behind = self.next_frame(item, prev[0] if prev is not None else None)
            i, t_ns, bgr = item
            t_proc = time.time(); t_m0 = None
            fast = behind > 0 or (prev is not None and (t_ns - prev[0]) * 1e-9 > 1.5 / max(self.args.fps, 1.0) and self.skip_old) \
                or (self.last_proc > 0.4 and self.skip_old)
            self.inp.pump()
            if self.odo is None:
                self.setup_odometry(bgr)
            g1280 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g1280, (self.Wo, self.Ho), interpolation=cv2.INTER_AREA)
            if self.cx0 is None:
                self.orientation(t_ns); self.t_first = t_ns
            if (not self.pitch_locked or n_since_vote >= self.args.pitch_every) and not self.pitch_busy:
                self.send_pitch(g1280, t_ns); n_since_vote = 0
            n_since_vote += 1
            yaw1, pitch1 = self.orientation(t_ns)
            pos_prev = pos.copy(); hgt_prev = hgt; key_len = 0.0; kdir = np.zeros(2)
            src = "start"; score = 1.0
            if prev is not None and self.resumed:
                prev = None; src = "resume"; self.resumed = False  # the capture was paused (F9): no step across the gap
            if prev is not None:
                t0, g0, _ = prev
                yaw0, pitch0 = self.orientation(t0)
                dt = (t_ns - t0) * 1e-9
                h = self.inp.hold_times(int(t0), int(t_ns))
                fwd_w = np.array([math.sin(yaw0), math.cos(yaw0)]); right_w = np.array([math.cos(yaw0), -math.sin(yaw0)])
                moving = h["T"] > 0.02
                # the game walks at one speed whatever the direction: W with D is the walking speed
                # along the diagonal, not sqrt(2) times it (integrate_keys); the old sum of the two
                # keys made every circle-strafed step 41% too long
                key_step = self.speed * (h["F"] * fwd_w + h["L"] * right_w)
                key_len = self.speed * h["T"]; kdir = h["F"] * fwd_w + h["L"] * right_w
                if not moving:
                    src = "still"
                elif dt > self.args.floor_max_dt or key_len > self.args.floor_max_step:
                    # the odometer fell behind (or a long pause): the floor cannot resolve a step this
                    # long (it sees 1-7 m of it, and cobbles repeat), so the key log bridges the gap
                    pos = pos + key_step; src = "keys"; score = 0.0
                else:
                    # the key log predicts the step; the floor is searched in a window around that
                    # prediction (a full scan from zero takes 3x longer and, on a periodic floor,
                    # can lock onto the wrong repeat) plus an explicit zero-motion test for "blocked"
                    win = self.args.floor_window / self.odo_scale
                    pf = self.speed * h["F"] / self.odo_scale
                    pl = self.speed * h["L"] / self.odo_scale
                    if win > 0:
                        fr = (pf - win, pf + win)
                        lr = (pl - win, pl + win) if (h["A"] + h["D"]) > 0.02 else (0.0, 0.0)
                    else:                                                # offline-style full scan
                        reach = min(1.5 * self.speed * dt + 0.3, self.args.floor_max_step) / self.odo_scale
                        fr = (-0.3, reach) if h["W"] >= h["S"] else (-reach, 0.3)
                        if (h["A"] + h["D"]) > 0.02:
                            lr = (-reach, reach) if (h["A"] > 0.02 and h["D"] > 0.02) else ((0.0, reach) if h["D"] > h["A"] else (-reach, 0.0))
                        else:
                            lr = (0.0, 0.0)
                    r = None; t_m0 = time.time()
                    try:
                        r = self.measure_step(g0, g, yaw0, pitch0, yaw1, pitch1, fr, lr, zero_test=win > 0, fast=fast)
                    except Exception as e:
                        self.errors += 1
                    if r is not None and r["score"] >= self.args.min_score:
                        score = r["score"]
                        if abs(r["fwd"]) < 0.05 and abs(r["lat"]) < 0.05:
                            src = "blocked"
                        else:
                            if self.args.tilt_margin > 0 and abs(r["fwd"]) >= 0.3 and r["score"] >= 0.4 and not fast:
                                self.n_tilt += 1
                                if self.n_tilt % max(1, self.args.tilt_every) == 0:
                                    t_best, s_best, s_level = self.odo.tilt_test(g0, g, yaw0, pitch0, yaw1, pitch1, r["fwd"], r["lat"])
                                    vote = t_best if (np.isfinite(s_level) and s_best - s_level >= self.args.tilt_margin) else 0.0
                                    self.tilt_hist = (self.tilt_hist + [vote])[-3:]
                                    if len(self.tilt_hist) == 3:
                                        self.tilt_now = float(np.median(self.tilt_hist))
                            ct, stt = math.cos(self.tilt_now), math.sin(self.tilt_now)
                            pos = pos + self.odo_scale * (ct * r["fwd"] * fwd_w + r["lat"] * right_w); hgt += self.odo_scale * r["fwd"] * stt; src = "floor"
                    else:
                        score = r["score"] if r else 0.0
                        pos = pos + key_step; src = "keys"
            vo = None
            if self.odo is not None and self.args.motion_height:
                try:
                    R1 = SP_rot_world_to_cam(float(yaw1), float(pitch1))
                    vo = self.motion_direction(g, R1, pos - pos_prev, kdir, hgt_prev, reset=(src in ("start", "resume") or prev is None))
                    good = vo is not None and vo["n"] >= 20 and vo["out"] < 0.85       # repetitive texture gives many bad tracks; the agreeing count is what matters
                    slope = vo["slope"] if good else None
                    now_s = time.time() if not self.replay else t_ns * 1e-9
                    # stairs: two consecutive solves steeper than 17 degrees that agree within 0.2 enter the mode (the first
                    # of them is credited too); a solve flatter than 8 degrees leaves it; between solves (the tracks die in
                    # a turn) the last direction holds for up to a second
                    entered = False
                    if good and abs(slope) > 0.2 and self.last_slope is not None and abs(self.last_slope) > 0.2 and abs(self.last_slope - slope) < 0.2:
                        entered = self.stairs_t is None
                        self.stairs_t = vo["t"].copy(); self.stairs_t_time = now_s
                    elif good and abs(slope) < 0.1:
                        self.stairs_t = None
                    elif self.stairs_t is not None and now_s - self.stairs_t_time > 1.0:
                        self.stairs_t = None
                    if good:
                        self.last_slope = slope
                    if entered:                                      # the frames just before were on the stairs too: credit the steep ones
                        for kl, sl_ in self.recent_steps:
                            if kl > 0.02 and sl_ is not None and abs(sl_) > 0.1:
                                hgt += kl * float(self.stairs_t[1])
                    self.recent_steps = (self.recent_steps + [(key_len, slope)])[-2:]
                    if self.stairs_t is not None and src in ("floor", "keys", "blocked") and key_len > 0.02:
                        # on stairs the floor model is wrong on the treads (kr5: 48 m across one turn of a spiral staircase):
                        # the step is the view's direction with the key log's length
                        if entered:
                            self.recent_steps = []                   # this frame is credited below, the earlier ones were just now
                        t3 = self.stairs_t; new_step = key_len * np.array([t3[0], t3[2]])
                        if self.trk is not None:
                            self.trk["b"] = self.trk["b"] + (new_step - (pos - pos_prev))
                        pos = pos_prev + new_step; hgt = hgt_prev + key_len * float(t3[1]); src = "stairs"
                    # under 17 degrees the floor's own height stands: the slope is pitch error or a street's grade
                except Exception as e:
                    self.errors += 1; self.trk = None
                # depth answers that came back: the dense vertical search on the frame pairs they belong to
                with self.fdepth_lock:
                    pend = self.fdepth_pending; self.fdepth_pending = []
                dv = None
                for fi, fda in pend:
                    try:
                        r = self.dense_vertical(fi, fda)
                    except Exception as e:
                        self.errors += 1; r = None
                        if getattr(self, "dense_err_said", 0) < 3:
                            self.dense_err_said = getattr(self, "dense_err_said", 0) + 1
                            import traceback; print(f"  dense vertical failed on frame {fi}: {e!r}\n" + traceback.format_exc()[-500:], flush=True)
                    if r is not None:
                        dv = r; self.dense_n += 1
                        if abs(r[0]) >= 0.1 and r[1] >= 0.05 and r[3] >= 0.03:   # a clear, peaked preference for a rise or a drop
                            T = next((f for f in self.ring if f["i"] == fi), None)
                            already = T["dy_applied"] if T is not None else 0.0
                            hgt += r[0] - already                    # the frame's vertical is now the dense answer, not the stairs mode's
                            if T is not None:
                                T["dy_applied"] = r[0]
                            src = "stairs" if src in ("floor", "keys", "blocked") else src
                self.dense_last = dv
            self.vo_n = vo["n"] if vo else 0
            self.last_key_len = key_len
            if prev is not None:
                self.counts[src] = self.counts.get(src, 0) + 1
            pose5 = [float(pos[0]), float(hgt), float(pos[1]), float(yaw1), float(pitch1)]
            self.out.put(("rec", int(t_ns), pose5, src, float(score), int(i), float(self.tilt_now), round(time.time() - t_proc, 4),
                          (vo["n"], round(vo["slope"], 4), round(vo["out"], 3)) if vo else None,
                          (round(self.dense_last[0], 3), round(self.dense_last[1], 3), self.dense_last[2], round(self.dense_last[3], 3)) if self.dense_last else None))
            self.dense_last = None
            self.n_processed += 1
            if behind <= 2 and time.time() - self.t_frame_sent >= self.frame_every:        # the newest view, for the viewer and the relocalizer
                self.t_frame_sent = time.time()
                ok_, buf_ = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok_:
                    self.out.put(("frame", int(i), int(t_ns), buf_.tobytes(), pose5))
            if self.args.motion_height and self.odo is not None:
                moving_now = src in ("floor", "keys", "blocked", "stairs") and key_len > 0.02
                self.ring.append(dict(i=int(i), t=t_ns * 1e-9, g=g, hp=self.odo.filt(g), R=SP_rot_world_to_cam(float(yaw1), float(pitch1)), pitch=float(pitch1),
                                      C=np.array([pos[0], self.cam_h + hgt, pos[1]], np.float64), moving=moving_now, dy_applied=float(hgt - hgt_prev), yaw=float(yaw1)))
                self.ring = self.ring[-40:]
                if moving_now:
                    okj, bj = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if okj:
                        self.out.put(("depth_req", int(i), bj.tobytes()))
            # keyframe?
            take = self.last_kf_pose is None
            if not take:
                lx, lz, lyaw = self.last_kf_pose
                take = math.hypot(pos[0] - lx, pos[1] - lz) >= self.args.kf_dist or abs(math.degrees(wrap(yaw1 - lyaw))) >= self.args.kf_turn
            if take:
                self.last_kf_pose = (pos[0], pos[1], yaw1)
                ok_, buf_ = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])    # the keyframe process writes these bytes as f00.jpg
                if ok_:
                    self.out.put(("kf", buf_.tobytes(), pose5, int(t_ns))); self.n_kf += 1
                else:
                    self.errors += 1
            self.last_dt = (t_ns - prev[0]) * 1e-9 if prev is not None else 0.0
            prev = (t_ns, g, i)
            tot = time.time() - t_proc; t_meas = (time.time() - t_m0) if t_m0 else 0.0; self.last_proc = tot
            self.timing.append((tot, t_meas, (t_proc - t_ns * 1e-9) if not self.replay else 0.0, fast))
            if len(self.timing) > 60:
                self.timing.pop(0)
            if fast:
                self.counts["fast"] = self.counts.get("fast", 0) + 1
            if time.time() - self.t_stat >= 1.0:
                self.t_stat = time.time(); self.out.put(("stat", self.stat()))
            if tot > 0.5 and time.time() - self.t_stall_said > 5:
                self.t_stall_said = time.time()
                print(f"  odometer: {tot:.2f}s on frame {i} ({src}; measuring {t_meas:.2f}s; {behind} frames waiting)", flush=True)
        self.out.put(("stat", self.stat())); self.out.put(("finished_odo",))

    def odometer_text(self):
        """How the odometer keeps up: seconds per frame (of it measuring), how old the frame was
        when taken, the share of frames done in fast mode."""
        if not self.timing:
            return None
        T = np.array([(a, b, c) for a, b, c, _ in self.timing]); nf = sum(1 for *_, f in self.timing if f)
        s = f"{np.median(T[:, 0]):.2f} s/frame (measuring {np.median(T[:, 1]):.2f}, worst {T[:, 0].max():.2f})"
        if not self.replay:
            s += f", frame age {np.median(T[:, 2]):.2f} s"
        if nf:
            s += f", fast {100 * nf / len(T):.0f}%"
        return s

    # ---- keyframes: DepthAnything + files, then hand to the worker


def boost_process(level):
    """Windows: raise the whole process's priority class (the odometry process)."""
    if os.name != "nt" or level == "normal":
        return False
    try:
        import ctypes
        k = ctypes.windll.kernel32
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), {"above": 0x8000, "high": 0x80}[level]))
    except Exception:
        return False


def SP_keyframe_cam(pose, cam_h, K):
    import stereo_points as SP
    return SP.keyframe_cam(pose, cam_h, K)


def SP_rot_world_to_cam(yaw, pitch):
    import stereo_points as SP
    return SP.rot_world_to_cam(yaw, pitch)


def odometry_process(args, md, cam_h, k_yaw, k_pitch, out_q, cmd_q):
    boost_process(args.odo_priority if args.source == "screen" else "normal")
    try:
        cv2.setNumThreads(max(2, (os.cpu_count() or 4) // 2))
    except Exception:
        pass
    OdoCore(args, md, cam_h, k_yaw, k_pitch, out_q, cmd_q).run()


# ----------------------------------------------------------------------------- the live mapper
class LiveMapper:
    def __init__(self, args):
        self.args = args
        self.md = Path(args.maps_dir) / args.map
        self.md.mkdir(parents=True, exist_ok=True); (self.md / "frames").mkdir(exist_ok=True)
        tpl = Path(args.maps_dir) / args.from_map if args.from_map else None
        for name in ("calibration.json", "masks.npz"):
            if not (self.md / name).exists():
                if tpl and (tpl / name).exists():
                    shutil.copy(tpl / name, self.md / name)
                elif name == "calibration.json":
                    raise SystemExit(f"{self.md / name} missing: give --from <map that has calibration.json>")
        cal = json.loads((self.md / "calibration.json").read_text())
        self.k_yaw = float(cal["mouse_rad_per_px"]); self.k_pitch = float(cal.get("pitch_rad_per_px", self.k_yaw))
        if args.cam_h is None:
            args.cam_h = G.camera_height(self.md, G.camera_height(tpl, 1.32) if tpl else 1.32)
        self.cam_h = float(args.cam_h)
        (self.md / "floor_speed.json").write_text(json.dumps(dict(speed=args.speed, cam_h=self.cam_h, pitch_offset_rad=0.0,
                                                                  note="live_map: pitch already corrected in the poses"), indent=1))
        for stale in ("burst_poses_fixed.npy", "burst_scales.npy", "stereo_tracks.npz"):
            if (self.md / stale).exists():
                (self.md / stale).unlink()
        self.speed = float(args.speed)
        self.replay = args.source != "screen"
        self.skip_old = (not self.replay) or args.realtime        # live: always take the newest frame
        if not os.path.exists(args.log):
            raise SystemExit(f"input log {args.log} not found (start the input logger, or --log)")
        self.capturing = False
        self.kf_q = queue.Queue()
        # the odometry process and what it tells us
        self.odo_proc = None; self.odo_out = None; self.odo_cmd = None; self.odo_stat = {}; self.hot = {}
        self.look = None; self.latest_jpg = None; self._frame_cache = (-1, None); self.source_done = False
        self.pitch_q = queue.Queue(); self.valid1280 = None; self.K1280 = None
        # odometry state
        self.lock = threading.Lock()
        self.rec = dict(t_ns=[], x=[], y=[], z=[], yaw=[], pitch=[], source=[], score=[], frame=[], tilt=[], proc=[], vo_n=[], vo_slope=[], vo_out=[], dv_y=[], dv_margin=[], dv_tiles=[], dv_sharp=[])
        self.counts = dict(floor=0, keys=0, still=0, blocked=0, resume=0)
        self.kf_frames = []               # indices into rec of the keyframes
        self.poses = []                   # keyframe poses written (x, 0, z, yaw, pitch)
        self.pitch0 = math.radians(args.pitch0) if args.pitch0 is not None else 0.0
        self.pitch_votes = []; self.pitch_locked = args.pitch0 is not None; self.pitch_recent = []
        self.n_processed = 0
        self.stopping = False; self.finished_odo = False; self.finished_all = False
        self.last_motion_t = time.time()      # the capture pauses itself after --idle-pause-min without a move key
        # planes worker
        self.n_kf = 0; self.kf_done = 0; self.worker_msgs = []; self.builds = 0; self.last_build_t = None; self.last_build_info = ""
        self.errors = 0
        self.worker = None; self.w_in = None; self.w_out = None
        self.last_kf_pose = None
        # the job board: keyframes waiting for their planes, claimed (by "local" or a remote
        # worker), done; remote workers pull through /api/work/* on the map server
        self.jlock = threading.Lock()
        self.jobs_pending = []; self.jobs_claimed = {}; self.jobs_done = set()
        self.remote_seen = {}; self.remote_done = 0; self.local_done = 0; self.job_fails = {}
        self.kf_stereo = {}; self.refreshes = {}; self.refresh_checked = 0       # stereo point counts; re-runs of keyframes that had none
        self.kf_counted = set()
        self.kf_written_all = False; self.worker_closed = False; self.started = False
        self.kf_proc = None; self.kfp_in = self.kfp_out = None; self.kf_sent = 0; self.kf_got = 0      # the keyframe writer process
        self.rl_proc = None; self.rl_in = self.rl_out = None; self.rl_bank_kf = 0; self.rl_bank_n = 0  # the relocalizer process
        self.reloc_last = None; self.rec_reloc = []; self.t_reloc_sent = 0.0; self.rl_sent = 0; self.rl_got = 0; self.rl_none = 0
        self.dp_proc = None; self.dp_in = None; self.dp_out = None                       # the depth service for the dense vertical search

    # ---- the odometry process: its messages, and the pitch vote it asks for
    def odo_reader(self):
        """Everything the odometry process reports, as it comes."""
        moving = ("floor", "keys", "blocked")
        while True:
            try:
                m = self.odo_out.get(timeout=0.5)
            except queue.Empty:
                if self.finished_odo:
                    break
                if self.odo_proc is not None and not self.odo_proc.is_alive():
                    self.errors += 1; print(f"the odometry process died (exit code {self.odo_proc.exitcode})", flush=True)
                    self.finished_odo = True; self.source_done = True; break
                continue
            kind = m[0]
            if kind == "rec":
                _, t_ns, p5, src, score, fr, tilt, proc, vo, dv = m
                with self.lock:
                    for k, v in (("t_ns", t_ns), ("x", p5[0]), ("y", p5[1]), ("z", p5[2]), ("yaw", p5[3]), ("pitch", p5[4]),
                                 ("source", src), ("score", score), ("frame", fr), ("tilt", tilt), ("proc", proc),
                                 ("vo_n", vo[0] if vo else 0), ("vo_slope", vo[1] if vo else None), ("vo_out", vo[2] if vo else None),
                                 ("dv_y", dv[0] if dv else None), ("dv_margin", dv[1] if dv else None), ("dv_tiles", dv[2] if dv else 0), ("dv_sharp", dv[3] if dv else None)):
                        self.rec[k].append(v)
                    self.n_processed += 1
                if src in moving:
                    self.last_motion_t = time.time()
            elif kind == "kf":
                _, jpg, p5, t_ns = m
                with self.lock:
                    self.kf_frames.append(len(self.rec["x"]) - 1)
                self.kf_q.put((jpg, np.array(p5, np.float32), int(t_ns))); self.n_kf += 1
            elif kind == "frame":
                _, i, t_ns, jpg, p5 = m
                self.latest_jpg = (int(i), jpg)
                if self.rl_in is not None and self.rl_bank_kf > 0 and time.time() - self.t_reloc_sent >= self.args.reloc_every:
                    self.t_reloc_sent = time.time(); self.rl_in.put(("frame", int(i), int(t_ns), jpg, list(p5))); self.rl_sent += 1
            elif kind == "depth_req":
                if self.dp_in is not None and self.dp_proc is not None and self.dp_proc.is_alive():
                    try:
                        self.dp_in.put(("depth_req", int(m[1]), m[2]))
                    except Exception:
                        pass
            elif kind == "look":
                self.look = (time.time(), m[1], m[2])
            elif kind == "pitch":
                self.pitch_q.put(m)
            elif kind == "hot":
                self.hot = dict(m[1])
            elif kind == "stat":
                self.odo_stat = m[1]; self.counts = dict(m[1].get("counts", self.counts))
            elif kind == "source_done":
                self.source_done = True
            elif kind == "finished_odo":
                self.finished_odo = True
            elif kind == "hello":
                print(f"  odometry process started (pid {m[1]})", flush=True)

    def pitch_thread(self):
        """Vertical-edge pitch votes on the frames the odometry process sends (every 10th until
        locked, then one in ten): a frame full of facades can take a second here, which is why
        it is not done next to the odometer."""
        while not self.finished_odo:
            try:
                _, jpg, t_ns, dcy = self.pitch_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.vote_pitch(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE), int(dcy))
            except Exception:
                self.errors += 1
            if self.odo_cmd is not None:
                self.odo_cmd.put(("pitch0", float(self.pitch0), bool(self.pitch_locked)))

    def vote_pitch(self, gray1280, dcy):
        if self.valid1280 is None:
            H0, W0 = gray1280.shape
            m1280 = G.load_screen_masks(self.md / "masks.npz", (H0, W0))
            v = np.ones((H0, W0), bool) if m1280 is None else ~m1280["any"]
            v[int(0.68 * H0):int(0.76 * H0), int(0.44 * W0):int(0.56 * W0)] = False
            self.valid1280 = v; self.K1280 = G.intrinsics(G.focal_from_fov(self.args.fov, W0), W0, H0)
        r = pitch_from_verticals(gray1280, self.valid1280, self.K1280)
        if r is None or r[1] < 15:
            return
        vote = r[0] + self.k_pitch * dcy                     # pitch0 that makes the integrated pitch match the verticals
        if not self.pitch_locked:
            self.pitch_votes.append(vote)
            self.pitch0 = float(np.median(self.pitch_votes))
            if len(self.pitch_votes) >= 5:
                self.pitch_locked = True
                print(f"pitch: locked from vertical edges in {len(self.pitch_votes)} frames: starting pitch {math.degrees(self.pitch0):+.1f} deg", flush=True)
        elif abs(vote - self.pitch0) < math.radians(12):
            self.pitch_recent = (self.pitch_recent + [vote])[-40:]      # a running median: the height from motion needs the pitch to half a degree
            self.pitch0 = float(np.median(self.pitch_recent))

    def keyframe_loop(self):
        """Keyframes: the pose goes into burst_poses.npy here (pose k is burst_k, whatever
        happens to its files), the frame goes to the keyframe process as a JPEG, and that
        process's answer queues the planes job.  Nothing heavy runs in this interpreter."""
        ctx = mp.get_context("spawn")
        self.kfp_in = ctx.Queue(); self.kfp_out = ctx.Queue()
        self.kf_proc = ctx.Process(target=keyframe_worker, args=(str(self.md), not self.args.no_da, self.kfp_in, self.kfp_out, self.args.odo_width), daemon=True)
        self.kf_proc.start()
        k = 0; said_dead = False
        while True:
            self.keyframe_pump()
            try:
                jpg, pose, t_ns = self.kf_q.get(timeout=0.2)
            except queue.Empty:
                if self.finished_odo and self.kf_q.empty() and self.kf_got >= self.kf_sent:
                    break
                if self.kf_got < self.kf_sent and not self.kf_proc.is_alive():
                    if not said_dead:
                        said_dead = True; self.errors += 1
                        print(f"keyframe process died with {self.kf_sent - self.kf_got} keyframes unwritten (exit code {self.kf_proc.exitcode})", flush=True)
                    self.kf_got = self.kf_sent
                continue
            with self.lock:                          # the pose is kept whatever happens to the files: pose k is burst_k
                self.poses.append(pose)
                P = np.array(self.poses, np.float32)
            try:
                atomic_save(self.md / "burst_poses.npy", P)
                atomic_save(self.md / "trajectory.npy", P[:, [0, 2]])
            except Exception as e:
                self.errors += 1
                print(f"keyframe {k}: saving the poses failed: {e!r}", flush=True)
            if self.kf_proc.is_alive():
                self.kfp_in.put((k, jpg, [float(v) for v in pose], int(t_ns))); self.kf_sent += 1
            else:
                self.errors += 1
                print(f"keyframe {k}: not written (the keyframe process is gone)", flush=True)
            k += 1
        try:
            self.kfp_in.put(None)
        except Exception:
            pass
        self.kf_written_all = True

    def keyframe_pump(self):
        """Answers of the keyframe process: a keyframe with depth gets its planes job."""
        if self.kfp_out is None:
            return
        while True:
            try:
                m = self.kfp_out.get_nowait()
            except queue.Empty:
                break
            if m[0] == "kf":
                _, k_, wrote, err = m; self.kf_got += 1
                if err:
                    self.errors += 1; print(err, flush=True)
                if wrote and self.w_in is not None:
                    with self.jlock:
                        self.jobs_pending.append(int(k_))
            elif m[0] == "error":
                self.errors += 1; print(f"  keyframe process: {m[2]}", flush=True)
            elif m[0] == "hello":
                print(f"  keyframe process started (pid {m[1]}{'' if m[2] else ', without depth'})", flush=True)
            elif m[0] == "nodepth":
                self.errors += 1
                print(f"DepthAnything unavailable ({m[1]}): keyframes are written without depth, so no planes", flush=True)

    def depth_pump(self):
        if self.dp_out is None:
            return
        while True:
            try:
                m = self.dp_out.get_nowait()
            except queue.Empty:
                break
            if m[0] == "fdepth":
                if self.odo_cmd is not None and not self.finished_odo and self.odo_proc is not None and self.odo_proc.is_alive():
                    try:
                        self.odo_cmd.put(("fdepth", int(m[1]), m[2]))
                    except Exception:
                        pass
            elif m[0] == "error":
                self.errors += 1; print(f"  depth service: {m[2]}", flush=True)
            elif m[0] == "hello":
                print(f"  depth service started (pid {m[1]}{'' if m[2] else ', without DepthAnything'})", flush=True)
                if self.odo_cmd is not None:
                    self.odo_cmd.put(("depth_ready",))

    def kf_backlog(self):
        """Keyframes taken but not yet on disk."""
        return self.kf_q.qsize() + max(0, self.kf_sent - self.kf_got)

    # ---- the relocalizer
    def reloc_feed(self, k):
        """Keyframe k has (new) stereo points: its landmarks go into the bank."""
        if self.rl_in is None:
            return
        with self.lock:
            pose = self.poses[k] if k < len(self.poses) else None
        if pose is not None:
            self.rl_in.put(("kf", int(k), [float(v) for v in pose]))

    def reloc_pump(self):
        if self.rl_out is None:
            return
        while True:
            try:
                m = self.rl_out.get_nowait()
            except queue.Empty:
                break
            if m[0] == "reloc":
                _, i, t_ns, pose, r = m; self.rl_got += 1
                if r is None:
                    self.rl_none += 1; continue
                rec = dict(t_ns=int(t_ns), frame=int(i), odo=pose, ok=bool(r.get("ok")), n_candidates=r.get("n_candidates", 0),
                           n_matches=r.get("n_matches", 0), n_inliers=r.get("n_inliers", 0), seconds=round(float(r.get("seconds", 0.0)), 3))
                if r.get("ok"):
                    rec.update(pos=r["pos"], odo_cam=r["odo"], d=r["d"], rms_px=round(r["rms_px"], 2), keyframes=r["keyframes"],
                               method=r.get("method"), weak=bool(r.get("weak")), known_r=r.get("known_r"))
                    if "pnp" in r:
                        rec["pnp"] = r["pnp"]
                self.rec_reloc.append(rec); self.reloc_last = (time.time(), rec)
            elif m[0] == "bank":
                self.rl_bank_n = int(m[3]); self.rl_bank_kf = int(m[4])
            elif m[0] == "error":
                self.errors += 1; print(f"  relocalizer: {m[1]}", flush=True)
            elif m[0] == "hello":
                print(f"  relocalizer started (pid {m[1]})", flush=True)

    def reloc_text(self):
        if self.rl_in is None:
            return None
        if self.reloc_last is None:
            return (f"landmarks: {self.rl_bank_n} from {self.rl_bank_kf} keyframes · frames sent {self.rl_sent}, answered {self.rl_got}"
                    + (f" ({self.rl_none} with no keyframe in reach)" if self.rl_none else "")) if self.rl_bank_kf else "no landmarks yet"
        t_r, rr = self.reloc_last
        age = time.time() - t_r
        if not rr["ok"]:
            return f"no fix ({rr['n_matches']} matches to {rr['n_candidates']} keyframes), {age:.0f} s ago"
        dx, dy, dz = rr["d"]
        import relocalize as RL
        txt = f"Δ {math.hypot(dx, dz):.2f} m {RL.compass(dx, dz)}" + (f" {dy:+.2f} up" if abs(dy) >= 0.3 else "") + f" · {rr['n_inliers']} pts from {len(rr['keyframes'])} kf"
        if "pnp" in rr:
            txt += f" · yaw {rr['pnp']['yaw_diff_deg']:+.1f}°"
        return txt + f" · {age:.0f} s ago"


    # ---- the job board
    REMOTE_ACTIVE_S = 180.0; CLAIM_TIMEOUT_S = 300.0        # a remote worker is busy for a minute or more per keyframe

    def remote_active(self):
        now = time.time()
        return [w for w, t in self.remote_seen.items() if now - t < self.REMOTE_ACTIVE_S]

    def refresh_pump(self):
        """A keyframe taken while turning on the spot has no stereo partner when its job runs
        (nothing 0.6 m away yet); once a later keyframe stands far enough from it and looks the
        same way, it is run again with that partner, so its walls come from stereo instead of
        DepthAnything alone (the cache is keyed on the stereo file, so the planes rebuild)."""
        import planes_work as PW
        with self.lock:
            P = list(self.poses)
        if self.refresh_checked >= len(P):
            return
        with self.jlock:
            busy = set(self.jobs_pending) | set(self.jobs_claimed)
            for k in range(self.refresh_checked, len(P)):
                for j in range(max(0, k - 80), k):
                    if self.kf_stereo.get(j) != 0 or j in busy or self.refreshes.get(j, 0) >= 2:
                        continue
                    if k in PW.choose_partners(j, P, n=self.args.span):
                        self.jobs_pending.append(j); busy.add(j); self.refreshes[j] = self.refreshes.get(j, 0) + 1
                        self.kf_stereo[j] = None; self.jobs_done.discard(j)
            self.refresh_checked = len(P)

    def job_pump(self):
        """Give stale remote claims back; hand jobs to the local worker when no remote worker
        is around; close the worker when everything is done."""
        if self.w_in is None:
            return
        self.refresh_pump()
        now = time.time()
        with self.jlock:
            for k, (w, t) in list(self.jobs_claimed.items()):
                if w != "local" and now - t > self.CLAIM_TIMEOUT_S:
                    self.jobs_claimed.pop(k); self.jobs_pending.insert(0, k)
            local_busy = any(w == "local" for w, _ in self.jobs_claimed.values())
            if self.jobs_pending and not local_busy:
                # jobs that failed remotely twice are done here; otherwise local works only without remote workers
                mine = [k for k in self.jobs_pending if self.job_fails.get(k, 0) >= 2]
                if mine or not self.remote_active():
                    k = (mine or self.jobs_pending)[0]; self.jobs_pending.remove(k); self.jobs_claimed[k] = ("local", now)
                    self.w_in.put(("job", k))
            if self.kf_written_all and not self.jobs_pending and not self.jobs_claimed and not self.worker_closed:
                self.worker_closed = True; self.w_in.put(None)

    def work_claim(self, worker):
        """A remote worker asks for a keyframe: the oldest pending one, with what it needs to know."""
        with self.jlock:
            self.remote_seen[worker] = time.time()
            avail = [k for k in self.jobs_pending if self.job_fails.get(k, 0) < 2]
            if not avail:
                return None
            k = avail[0]; self.jobs_pending.remove(k); self.jobs_claimed[k] = (worker, time.time())
            poses = list(self.poses)
        import planes_work as PW
        prev = PW.choose_partners(k, poses, n=self.args.span) if k < len(poses) else []
        return dict(k=k, pose=[float(v) for v in poses[k]] if k < len(poses) else None, prev=prev, partners=prev, n_poses=len(poses),
                    cam_h=self.cam_h, fov=self.args.fov, span=self.args.span, map=self.args.map)

    def work_file(self, rel):
        """Bytes of a map file a remote worker may read."""
        rel = rel.replace("\\", "/").lstrip("/")
        ok = rel in ("masks.npz", "calibration.json", "burst_poses.npy", "floor_speed.json") or \
            (rel.startswith("frames/burst_") and rel.split("/")[-1] in ("f00.jpg", "depth.npz") and ".." not in rel)
        if not ok:
            return None
        if rel == "burst_poses.npy":                 # from memory: the file on disk is being replaced as keyframes arrive
            import io
            with self.lock:
                P = np.array(self.poses, np.float32).reshape(-1, 5)
            buf = io.BytesIO(); np.save(buf, P)
            return buf.getvalue()
        p = self.md / rel
        if not p.is_file():
            return None
        return p.read_bytes()

    def work_result(self, k, worker, meta, blob):
        """A remote worker posts keyframe k's cache entry and stereo file (a zip)."""
        import io, zipfile
        k = int(k)
        if str(meta.get("failed", "")) not in ("", "0", "False"):
            with self.jlock:
                self.jobs_claimed.pop(k, None); self.job_fails[k] = self.job_fails.get(k, 0) + 1
                if k not in self.jobs_done:
                    self.jobs_pending.insert(0, k)
                self.remote_seen[worker] = time.time()
            self.worker_msgs.append(f"keyframe {k} failed on {worker}: {meta.get('error', '')[:120]}")
            self.errors += 1
            return dict(ok=True, k=k, requeued=True)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
            if "cache.npz" not in names:
                raise ValueError("no cache.npz in the result")
            cdir = self.md / "planes_cache"; cdir.mkdir(exist_ok=True)
            tmp = cdir / f"burst_{k:04d}.tmp.npz"; tmp.write_bytes(zf.read("cache.npz")); os.replace(tmp, cdir / f"burst_{k:04d}.npz")
            sp = self.md / "frames" / f"burst_{k:04d}" / "stereo.npz"
            if "stereo.npz" in names:
                tmp = sp.with_suffix(".tmp.npz"); tmp.write_bytes(zf.read("stereo.npz")); os.replace(tmp, sp)
                import planes_work as PW
                PW.set_mtime(sp, meta.get("stereo_mtime"))
            elif sp.exists():
                sp.unlink()
        with self.jlock:
            self.jobs_claimed.pop(k, None); self.jobs_done.add(k); self.remote_done += 1
            self.remote_seen[worker] = time.time()
        try:
            self.kf_stereo[k] = int(float(meta.get("n_stereo") or 0))
        except ValueError:
            self.kf_stereo[k] = 0
        if self.kf_stereo[k] > 0:
            self.reloc_feed(k)
        if k not in self.kf_counted:
            self.kf_counted.add(k); self.kf_done += 1
        if self.w_in is not None:
            self.w_in.put(("remote_done", k))
        self.worker_msgs.append(f"keyframe {k} by {worker}: {meta.get('n_planes')} planes, {meta.get('n_stereo')} stereo points ({float(meta.get('seconds', 0)):.0f}s)")
        return dict(ok=True, k=k)

    def work_status(self):
        with self.jlock:
            return dict(pending=len(self.jobs_pending), claimed=len(self.jobs_claimed), done=len(self.jobs_done) + self.local_done,
                        remote_workers=self.remote_active(), remote_done=self.remote_done, local_done=self.local_done,
                        keyframes=self.n_kf, finished=self.finished_all, state=("waiting for " + self.args.toggle_key) if not self.started else ("stopping" if self.stopping else ("mapping" if self.capturing else "paused")))

    def worker_pump(self):
        if self.w_out is None:
            return
        while True:
            try:
                m = self.w_out.get_nowait()
            except queue.Empty:
                break
            if m[0] == "done":
                k_ = int(m[1]); self.local_done += 1; self.kf_stereo[k_] = int(m[3])
                if self.kf_stereo[k_] > 0:
                    self.reloc_feed(k_)
                if k_ not in self.kf_counted:
                    self.kf_counted.add(k_); self.kf_done += 1
                with self.jlock:
                    self.jobs_claimed.pop(k_, None); self.jobs_done.add(k_)
                self.worker_msgs.append(f"keyframe {m[1]}: {m[2]} planes, {m[3]} stereo points ({m[4]:.0f}s)")
            elif m[0] == "built":
                self.builds += 1; self.last_build_t = time.time()
                self.last_build_info = f"{m[2]:,} tiles, {m[3]} surfaces from {m[1]} keyframes in {m[4]:.0f}s"
                print(f"  map built: {self.last_build_info}", flush=True)
            elif m[0] == "error":
                self.errors += 1; print(f"  worker error (keyframe {m[1]}): {m[2]}", flush=True)
                if m[1] >= 0:
                    with self.jlock:
                        self.jobs_claimed.pop(int(m[1]), None); self.jobs_done.add(int(m[1]))
            elif m[0] == "finished":
                self.finished_all = True
            elif m[0] == "hello":
                print(f"  planes worker started (pid {m[1]})", flush=True)

    # ---- what the viewer asks for
    def pose(self, world=None):
        with self.lock:
            if not self.rec["x"]:
                return dict(x=0.0, y=self.cam_h, z=0.0, yaw=0.0, pitch=0.0, source="waiting", score=0.0, frame=0)
            x, z = self.rec["x"][-1], self.rec["z"][-1]; src = self.rec["source"][-1]; sc = self.rec["score"][-1]; fr = self.rec["frame"][-1]
            y_floor = self.rec["y"][-1]
            yaw, pitch = self.rec["yaw"][-1], self.rec["pitch"][-1]
        if self.look is not None and time.time() - self.look[0] < 1.0:      # the mouse between frames
            yaw, pitch = self.look[1], self.look[2]
        out = dict(x=x, y=self.cam_h + y_floor, z=z, yaw=yaw, pitch=pitch, source=src, score=sc, frame=fr, floor_y=y_floor, tilt_deg=self.odo_stat.get("tilt_deg", 0.0))
        if self.reloc_last is not None and time.time() - self.reloc_last[0] < 15.0:
            t_r, rr = self.reloc_last
            if rr["ok"]:
                out["reloc"] = dict(ok=True, x=rr["pos"][0], y=rr["pos"][1], z=rr["pos"][2], ox=rr["odo_cam"][0], oy=rr["odo_cam"][1], oz=rr["odo_cam"][2],
                                    dx=rr["d"][0], dy=rr["d"][1], dz=rr["d"][2], n=rr["n_inliers"], kfs=len(rr["keyframes"]), age_s=round(time.time() - t_r, 1),
                                    yaw_diff_deg=(rr["pnp"]["yaw_diff_deg"] if "pnp" in rr else None), frame=rr["frame"])
            else:
                out["reloc"] = dict(ok=False, matches=rr["n_matches"], candidates=rr["n_candidates"], age_s=round(time.time() - t_r, 1), frame=rr["frame"])
        return out

    def status(self):
        c = self.counts
        return dict(mode="replay" if self.replay else "live", keyframes_total=self.n_kf, keyframes_done=self.kf_done,
                    backlog=self.n_kf - self.kf_done, building=False, last_build_s=(time.time() - self.last_build_t) if self.last_build_t else None,
                    frames=f"{self.odo_stat.get('n_processed', self.n_processed)} of {self.odo_stat.get('n_received', 0)}", odometry=f"floor {c['floor']} · keys {c['keys']} · still {c['still']} · blocked {c['blocked']}" + (f" · stairs {c['stairs']}" if c.get('stairs') else ""),
                    pitch0=f"{math.degrees(self.pitch0):+.1f}° " + ((f"±{math.degrees(np.median(np.abs(np.array(self.pitch_recent) - self.pitch0))):.1f}° over {len(self.pitch_recent)} votes" if len(self.pitch_recent) >= 5 else "locked") if self.pitch_locked else f"({len(self.pitch_votes)} votes)"),
                    camera=f"{self.cam_h:.2f} m", motion_points=self.odo_stat.get("vo_n"),
                    odometer=self.odo_stat.get("odometer"), frame_gap_s=self.odo_stat.get("last_dt"), keyframe_backlog=(self.kf_backlog() or None), last_build=self.last_build_info,
                    reloc=self.reloc_text(),
                    workers=(f"{len(self.remote_active())} remote ({self.remote_done} done) + local ({self.local_done} done)" if self.remote_seen else f"local ({self.local_done} done)"),
                    state=("finished" if self.finished_all else "stopping" if self.stopping else
                           (f"mapping ({self.args.toggle_key} pauses, {self.args.save_key} saves)" if self.capturing else
                            (f"paused ({self.args.toggle_key} resumes, {self.args.save_key} saves)" if self.started else f"waiting: tap {self.args.toggle_key} in the game to start"))),
                    errors=(self.errors + int(self.odo_stat.get("errors", 0))) or None)

    def path(self):
        with self.lock:
            return dict(x=[round(v, 3) for v in self.rec["x"]], z=[round(v, 3) for v in self.rec["z"]], y=[round(v, 3) for v in self.rec["y"]], source=list(self.rec["source"]))

    def frame_jpeg(self, world=None):
        """The newest view the odometry process sent, at 640 wide."""
        lj = self.latest_jpg
        if lj is None:
            return None
        i, jpg = lj
        if self._frame_cache[0] != i:
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return self._frame_cache[1]
            small = cv2.resize(bgr, (640, int(round(bgr.shape[0] * 640 / bgr.shape[1]))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self._frame_cache = (i, buf.tobytes() if ok else None)
        return self._frame_cache[1]

    def waypoints(self):
        p = self.md / "waypoints.json"
        try:
            return json.loads(p.read_text()) if p.exists() else []
        except Exception:
            return []

    # ---- finish: the files stream_map.py would have written
    def write_summary(self):
        with self.lock:
            r = {k: list(v) for k, v in self.rec.items()}; kf = list(self.kf_frames)
        if not r["x"]:
            return
        x = np.array(r["x"]); z = np.array(r["z"])
        L = float(np.hypot(np.diff(x), np.diff(z)).sum()) if len(x) > 1 else 0.0
        (self.md / "odometry.json").write_text(json.dumps(dict(t_ns=r["t_ns"], x=r["x"], y=r["y"], z=r["z"], tilt=r["tilt"], yaw=r["yaw"], pitch=r["pitch"], source=r["source"],
                                                                score=r["score"], stream_frame=r["frame"], proc_s=r["proc"], motion_points=r["vo_n"], motion_slope=r["vo_slope"], motion_outliers=r["vo_out"],
                                                                dense_dy=r["dv_y"], dense_margin=r["dv_margin"], dense_tiles=r["dv_tiles"], dense_sharp=r["dv_sharp"],
                                                                keyframes=kf, path_m=L, cam_h=self.cam_h,
                                                                pitch0_rad=self.pitch0, reloc=self.rec_reloc, live=True, source_dir=str(self.args.source)), indent=0))
        c = self.counts
        print(f"odometry: {len(x) - 1} steps, floor {c['floor']}, keys {c['keys']}, still {c['still']}, blocked {c['blocked']}, stairs {c.get('stairs', 0)}; path {L:.1f} m; "
              f"{self.n_kf} keyframes -> {self.md}", flush=True)

    # ---- run
    def run(self):
        a = self.args
        ctx = mp.get_context("spawn")
        self.odo_out = ctx.Queue(); self.odo_cmd = ctx.Queue()
        self.odo_proc = ctx.Process(target=odometry_process, args=(a, str(self.md), self.cam_h, self.k_yaw, self.k_pitch, self.odo_out, self.odo_cmd), daemon=True)
        self.odo_proc.start()
        if a.motion_height and not a.no_da:
            self.dp_in = ctx.Queue(); self.dp_out = ctx.Queue()
            self.dp_proc = ctx.Process(target=depth_worker, args=(self.dp_in, self.dp_out, a.odo_width), daemon=True)
            self.dp_proc.start()
        if not a.no_planes:
            self.w_in = ctx.Queue(); self.w_out = ctx.Queue()
            self.worker = ctx.Process(target=planes_worker, args=(str(self.md), self.cam_h, a.fov, a.span, a.build_every, a.map, self.w_in, self.w_out), daemon=True)
            self.worker.start()
            if a.reloc_every > 0:
                self.rl_in = ctx.Queue(); self.rl_out = ctx.Queue()
                self.rl_proc = ctx.Process(target=reloc_worker, args=(str(self.md), self.cam_h, a.fov, self.rl_in, self.rl_out), daemon=True)
                self.rl_proc.start()
        srv = None
        if not a.no_server:
            import map_server as MS
            srv = MS.serve(self.md, self, a.map, a.port, background=True)
        wait_key = (not self.replay) and not a.no_wait
        print(f"{'replaying ' + str(a.source) if self.replay else 'capturing the screen'} -> {self.md}  (camera {self.cam_h:.2f} m, keyframes every {a.kf_dist} m / {a.kf_turn} deg)", flush=True)
        if wait_key:
            print(f"  waiting: switch to the game and tap {a.toggle_key} to START the capture ({a.toggle_key} again pauses/resumes); {a.save_key} saves and finishes", flush=True)
        elif not self.replay:
            print(f"  in the game: {a.toggle_key} pauses/resumes, {a.save_key} saves and finishes", flush=True)
        threading.Thread(target=self.odo_reader, daemon=True, name="odometry-reader").start()
        threading.Thread(target=self.pitch_thread, daemon=True, name="pitch").start()
        kf_t = threading.Thread(target=self.keyframe_loop, daemon=True, name="keyframes"); kf_t.start()
        if not wait_key:                                 # the odometry process starts its source by itself in this case
            self.started = True; self.capturing = True; self.t_started = self.last_motion_t = time.time()
        t_last = time.time(); t_start = t_last; last_toggle = 0
        try:
            while True:
                time.sleep(0.25)
                self.worker_pump(); self.job_pump(); self.reloc_pump(); self.depth_pump()
                if not self.replay and not self.stopping:
                    tog = self.hot.get(a.toggle_key, 0)
                    if tog != last_toggle:
                        last_toggle = tog
                        if not self.started:
                            self.odo_cmd.put(("start",)); self.started = True; self.capturing = True; self.t_started = self.last_motion_t = time.time(); t_start = time.time()
                            print(f"\n[{a.toggle_key}] capture started", flush=True)
                        elif self.capturing:
                            self.odo_cmd.put(("pause",)); self.capturing = False
                            print(f"\n[{a.toggle_key}] paused ({a.toggle_key} resumes, {a.save_key} saves); stand still, the odometry continues from here", flush=True)
                        else:
                            self.odo_cmd.put(("resume",)); self.capturing = True; self.last_motion_t = time.time()
                            print(f"\n[{a.toggle_key}] resumed", flush=True)
                    if self.capturing and a.idle_pause_min > 0 and time.time() - self.last_motion_t > a.idle_pause_min * 60:
                        self.odo_cmd.put(("pause",)); self.capturing = False
                        print(f"\nno move key for {a.idle_pause_min:g} min: capture paused ({a.toggle_key} resumes, {a.save_key} saves); "
                              f"a mapper left running otherwise fills the drive at ~5 GB an hour", flush=True)
                    if self.hot.get(a.save_key, 0) >= 1:
                        print(f"\n[{a.save_key}] save requested from the game", flush=True); self.stop()
                if not self.stopping and self.started and self.source_done:
                    self.stop()
                if time.time() - t_last >= 10 and self.started:
                    t_last = time.time(); p = self.pose()
                    print(f"  {t_last - t_start:5.0f}s  frames {self.odo_stat.get('n_processed', self.n_processed)}/{self.odo_stat.get('n_received', 0)}  x {p['x']:.1f} z {p['z']:.1f} yaw {math.degrees(p['yaw']):.0f}  "
                          f"keyframes {self.n_kf} (planes done {self.kf_done}, builds {self.builds}; {self.status()['workers']})  {self.status()['odometry']}"
                          f"  odometer {self.odo_stat.get('odometer') or '-'}" + (f"  keyframe backlog {self.kf_backlog()}" if self.kf_backlog() > 3 else "")
                          + (f"  reloc {self.reloc_text()}" if self.rl_in is not None else ""), flush=True)
                if self.stopping and self.finished_odo and not kf_t.is_alive() and not getattr(self, "_summary_written", False):
                    self._summary_written = True
                    self.write_summary()
                    if self.worker is not None and not self.finished_all:
                        print("  the planes worker is finishing the backlog; the viewer stays up (Ctrl-C to quit)", flush=True)
                if self.stopping and getattr(self, "_summary_written", False) and (self.finished_all or self.worker is None):
                    if not getattr(self, "_said_done", False):
                        self._said_done = True
                        print(f"done. offline refinement:\n  py -3.12 stereo_points.py --map {a.map} --maps-dir {a.maps_dir}\n  py -3.12 fit_bundle.py --map {a.map} --maps-dir {a.maps_dir}\n"
                              f"  py -3.12 stereo_points.py --map {a.map} --maps-dir {a.maps_dir}\n  py -3.12 fit_walk.py --map {a.map} --maps-dir {a.maps_dir} --fix-poses\n"
                              f"  py -3.12 plane_model.py --map {a.map} --maps-dir {a.maps_dir}", flush=True)
                        if a.exit_when_done:
                            break
                        print("  viewer still serving; Ctrl-C to quit", flush=True)
        except KeyboardInterrupt:
            print("\nCtrl-C", flush=True)
            if not self.stopping:
                self.stop()
                try:
                    while not (self.finished_odo and not kf_t.is_alive()):
                        time.sleep(0.2); self.worker_pump()
                    self.write_summary()
                except KeyboardInterrupt:
                    pass
        finally:
            for pr in (self.worker, self.kf_proc, self.rl_proc, self.odo_proc, self.dp_proc):
                if pr is not None and pr.is_alive():
                    pr.terminate()
            if srv is not None:
                srv.shutdown()

    def stop(self):
        self.stopping = True; self.capturing = False; self.started = True
        if self.odo_cmd is not None:
            self.odo_cmd.put(("stop",))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="the map to write"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--from", dest="from_map", default=None, help="map whose calibration.json, masks.npz and camera height to start from")
    ap.add_argument("--log", default=None, help="input logger jsonl (default D:\\caps\\input.jsonl or /mnt/d/caps/input.jsonl)")
    ap.add_argument("--source", default="screen", help="'screen' (capture live) or a directory with stream.jsonl to replay / tail")
    ap.add_argument("--replay-speed", type=float, default=0.0, help="replay pacing: 0 as fast as possible, 1 real time")
    ap.add_argument("--tail", action="store_true", help="with --source <dir>: the cartographer is writing it now, start at its end")
    ap.add_argument("--max-frames", type=int, default=None, help="replay only this many frames")
    ap.add_argument("--start-frame", type=int, default=0, help="replay from this stream frame")
    ap.add_argument("--replay-skip", type=int, default=1, help="replay every Nth frame (imitates the live odometer falling behind)")
    ap.add_argument("--realtime", action="store_true", help="replay at the recorded pace and drop frames the odometer cannot keep up with, exactly as the live capture does")
    ap.add_argument("--floor-max-dt", type=float, default=0.8, help="longer gaps between processed frames are bridged with the key log, not the floor (s)")
    ap.add_argument("--floor-window", type=float, default=0.5, help="search the floor this far (m) either side of the step the keys predict, plus a zero-motion test; 0 scans the whole range like stream_map")
    ap.add_argument("--floor-max-step", type=float, default=3.0, help="the floor search never looks farther than this per step (m); a periodic floor matches the wrong repeat beyond it")
    ap.add_argument("--fps", type=float, default=6.0); ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="stop saving stream frames when the map drive has less than this free (the mapping goes on)")
    ap.add_argument("--idle-pause-min", type=float, default=20.0, help="pause the capture by itself after this many minutes without a move key (0: never)")
    ap.add_argument("--fov", type=float, default=103.0)
    ap.add_argument("--cam-h", type=float, default=None, help="camera height (default: --from map's calibrated value, else 1.32)")
    ap.add_argument("--speed", type=float, default=5.5, help="the game's walking speed (m/s) for the key-log fallback")
    ap.add_argument("--pitch0", type=float, default=None, help="starting pitch in degrees (default: measured from vertical edges)")
    ap.add_argument("--pitch-every", type=int, default=3, help="once locked, vote the pitch from vertical edges every this many frames (running median of 40)")
    ap.add_argument("--kf-dist", type=float, default=1.0); ap.add_argument("--kf-turn", type=float, default=15.0)
    ap.add_argument("--odo-width", type=int, default=480, help="frame width for the floor search (stream_map uses 640 offline; 480 keeps the live odometer near 3 frames a second)")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--odo-priority", default="above", choices=("normal", "above", "high"), help="Windows thread priority of the live odometer (above: it gets a core before the game's threads when they compete)")
    ap.add_argument("--gun-grow", type=int, default=16)
    ap.add_argument("--tilt-margin", type=float, default=0.04, help="a sloped floor must beat the level one by this much consensus before the slope is believed (0 keeps the floor flat)")
    ap.add_argument("--tilt-every", type=int, default=3, help="test the floor's slope every this many measured steps")
    ap.add_argument("--span", type=int, default=3, help="stereo: match a keyframe with this many previous ones")
    ap.add_argument("--build-every", type=float, default=20.0, help="seconds between merges of the whole map (at least twice the last merge's duration)")
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--no-da", action="store_true", help="skip DepthAnything (keyframes without depth: no planes)")
    ap.add_argument("--no-planes", action="store_true", help="odometry and keyframes only")
    ap.add_argument("--reloc-every", type=float, default=1.0, help="seconds between relocalizations of the live frame against the mapped landmarks (0: none)")
    ap.add_argument("--motion-height", action="store_true", help="stairs from the direction of motion seen by tracked corners (experimental: right in sign and slope on kr5's staircases, but it still misses most stair frames and fires twice on flat kingsrow3; off until the simulator gives ground truth to tune it on)")
    ap.add_argument("--toggle-key", default="F9", help="key (as the input logger names it) that starts, pauses and resumes the capture from inside the game")
    ap.add_argument("--save-key", default="F10", help="key that saves and finishes (F10 also opens the game's menu, fine at the end)")
    ap.add_argument("--no-wait", action="store_true", help="start capturing at once instead of waiting for the key")
    ap.add_argument("--exit-when-done", action="store_true", help="quit when the source ends and the planes are built (replay tests)")
    args = ap.parse_args()
    if args.log is None:
        args.log = "/mnt/d/caps/input.jsonl" if os.name != "nt" else r"D:\caps\input.jsonl"
    LiveMapper(args).run()


if __name__ == "__main__":
    mp.freeze_support()
    main()
