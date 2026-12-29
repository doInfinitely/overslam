#!/usr/bin/env python3
"""Web viewer for the plane world: fly through the map from any computer on
the network, watch it grow while a capture runs, snap to Mei.

  py -3.12 map_server.py --map kingsrow3_stream --maps-dir D:\\maps             # a finished map
  py -3.12 map_server.py --map kingsrow3_stream --maps-dir D:\\maps --replay    # Mei walks the recorded path again
  (live_map.py starts this server itself while it maps, with the live pose)

Then open  http://<this machine>:8765/  on the other computer (Windows: allow
python through the firewall once, or
  netsh advfirewall firewall add rule name="overslam map" dir=in action=allow protocol=TCP localport=8765).

The page is web/index.html + web/app.js (three.js, vendored in web/).  The
server reloads planes_world.npz whenever plane_model.py (or live_map.py)
rewrites it, and the page picks the new version up on its next poll.

  GET /                 the viewer
  GET /api/state        pose of Mei, model version, counters, waypoints (polled 3x per second)
  GET /api/model        the tiles: gzip'd binary (header json + int16 cm corners, colours, shade, surface, keyframe)
  GET /api/path         the walked path (x, z per frame) and the keyframe cameras
  GET /api/frame.jpg    what Mei sees (the newest stream frame live; the nearest keyframe otherwise)
  GET /api/waypoints    maps/<map>/waypoints.json when present (the planner's queue, later)
  GET /api/nav          nav_live's ground, frontier, runs and path (maps/<map>/nav_state.npz): gzip'd binary, 304 on ?v=<version>
  GET/POST /api/nav/goal  the planner's goal (maps/<map>/nav_goal.json): POST {"east","north"[,"height"]} sets it, {} clears it
  POST /api/odo/hint    nav_drive -> the live odometer: {"t","clear"} the clearance ahead, {"blocked_since"} undo key-bridged motion since
  GET /api/points       the owned-points world around the player (maps/<map>/nav_points.npz from nav_live): gzip'd binary, 304 on ?v=
  live_map.py only (planes_remote.py's protocol):
  GET /api/work/claim?worker=NAME      the next keyframe needing planes (204 when none)
  GET /api/work/file?path=frames/burst_0012/depth.npz   a map file the worker needs
  POST /api/work/result?k=12&worker=NAME&...            the zip with cache.npz (+ stereo.npz)
  GET /api/work/status
"""
from __future__ import annotations

import argparse
import gzip
import struct
import json
import math
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

WEB_DIR = Path(__file__).resolve().parent / "web"
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
           (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180),
           (0, 0, 128), (128, 128, 128)]


def shade_factor(quads):
    """The same little directional light fly_planes.py bakes in, as a factor per tile."""
    e1 = quads[:, 1] - quads[:, 0]; e2 = quads[:, 3] - quads[:, 0]
    n = np.cross(e1, e2); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    light = np.array([0.3, 0.8, -0.5]); light /= np.linalg.norm(light)
    return 0.65 + 0.35 * np.abs(n @ light)


def pack_world(z, version):
    """planes_world arrays -> (meta, gzip'd blob).  Blob: u32 header length, header json, then
    the arrays back to back: corners int16 cm (n,4,3), colours u8 (n,3), shade u8 (n),
    surface u32 (n), keyframe u16 (n)."""
    quads = np.asarray(z["quads"], np.float32); n = len(quads)
    cols = np.asarray(z["cols"], np.uint8).reshape(n, 3)
    gid = np.asarray(z["gid"]).astype(np.uint32); burst = np.asarray(z["burst"]).astype(np.uint16)
    q16 = np.clip(np.round(quads * 100.0), -32767, 32767).astype("<i2")
    sh = np.clip(np.round(shade_factor(quads.astype(np.float64)) * 255), 0, 255).astype(np.uint8)
    # tile flags: bit 0 = level (floor-like) tile; the storeys are the height bands the level tiles fill
    e1 = quads[:, 1] - quads[:, 0]; e2 = quads[:, 3] - quads[:, 0]
    nrm = np.cross(e1, e2); nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
    level = np.abs(nrm[:, 1]) > 0.7
    flags = level.astype(np.uint8)
    yc = quads[:, :, 1].mean(1)
    area = np.linalg.norm(np.cross(e1, e2), axis=1)
    levels = []
    surf_all = np.asarray(z["surfaces"]) if "surfaces" in z.files else np.zeros((0, 6))
    exact = level.copy()
    if surf_all.shape[1] >= 8:                       # storeys from exactly placed level surfaces only (no depth mirages)
        exact &= surf_all[np.asarray(z["gid"]).astype(int), 7] >= 2
    if exact.any():
        band = 0.5
        bins = np.floor(yc[exact] / band + 0.5).astype(int)
        for b_ in np.unique(bins):
            a_ = float(area[exact][bins == b_].sum())
            if a_ >= 15.0:
                levels.append(dict(y=float(b_ * band), area_m2=round(a_, 1)))
    parts = [q16.tobytes(), cols.tobytes(), sh.tobytes(), gid.astype("<u4").tobytes(), burst.astype("<u2").tobytes(), flags.tobytes()]
    surf = np.asarray(z["surfaces"]) if "surfaces" in z.files else np.zeros((0, 6))
    cams = np.asarray(z["cams"], np.float64) if "cams" in z.files else np.zeros((0, 3))
    meta = dict(version=version, n=int(n), n_surfaces=int(len(surf)), n_keyframes=int(len(cams)),
                area_m2=float(surf[:, 4].sum()) if len(surf) else 0.0,
                cams=np.round(cams, 3).tolist(),
                yaws=np.round(np.asarray(z["yaws"], np.float64), 4).tolist() if "yaws" in z.files else [],
                pitches=np.round(np.asarray(z["pitches"], np.float64), 4).tolist() if "pitches" in z.files else [],
                bursts=np.asarray(z["bursts"]).astype(int).tolist() if "bursts" in z.files else [],
                palette=PALETTE, layout=["q_i16cm", "col_u8", "shade_u8", "gid_u32", "kf_u16", "flags_u8"], levels=levels)
    hdr = json.dumps(meta).encode()
    raw = np.array([len(hdr)], "<u4").tobytes() + hdr + b"".join(parts)
    return meta, gzip.compress(raw, compresslevel=3)


class WorldFile:
    """planes_world.npz of a map, re-read when it changes on disk."""

    def __init__(self, md: Path):
        self.md = Path(md); self.path = self.md / "planes_world.npz"
        self.lock = threading.Lock(); self.version = 0; self.meta = None; self.blob = b""
        self._mtime = None; self._checked = 0.0
        self.refresh()

    def refresh(self, force=False):
        now = time.time()
        if not force and now - self._checked < 1.5:
            return
        self._checked = now
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        if not force and self._mtime is not None and st.st_mtime == self._mtime and st.st_size == self._size:
            return
        # the writer may still be mid-write: wait for the size to settle
        for _ in range(20):
            time.sleep(0.2)
            st2 = self.path.stat()
            if st2.st_mtime == st.st_mtime and st2.st_size == st.st_size:
                break
            st = st2
        try:
            z = np.load(self.path, allow_pickle=False)
            version = int(st.st_mtime * 10) % 2_000_000_000
            meta, blob = pack_world(z, version)
        except Exception as e:                       # half-written file: try again on the next poll
            print(f"map_server: could not read {self.path.name}: {e}", flush=True); return
        with self.lock:
            self.meta, self.blob, self.version = meta, blob, version
            self._mtime, self._size = st.st_mtime, st.st_size
        print(f"map_server: model v{version}: {meta['n']:,} tiles, {meta['n_surfaces']} surfaces, {meta['n_keyframes']} keyframes, "
              f"{len(blob) / 1e6:.1f} MB gzip'd", flush=True)


class ReplayState:
    """Pose provider for a finished map: Mei stands at the last keyframe, or (replay) walks
    odometry.json again in real time, looping."""

    def __init__(self, md: Path, replay=False, cam_h=None):
        self.md = Path(md); self.replay = replay
        self.odo = None
        p = self.md / "odometry.json"
        if p.exists():
            self.odo = json.loads(p.read_text())
        import carto_geom as G
        self.cam_h = float(cam_h) if cam_h else G.camera_height(self.md)
        self.t0 = time.time()
        self._frame_cache = {}

    def _poses(self):
        """(t_s, x, z, yaw, pitch, source, score) arrays of the walk."""
        if self.odo is None:
            return None
        o = self.odo
        t = (np.asarray(o["t_ns"], np.float64) - o["t_ns"][0]) * 1e-9
        return t, np.asarray(o["x"]), np.asarray(o["z"]), np.asarray(o["yaw"]), np.asarray(o["pitch"]), o.get("source"), o.get("score")

    def pose(self, world: WorldFile):
        P = self._poses()
        if P is not None and self.replay:
            t, x, z, yaw, pitch, src, sc = P
            tt = (time.time() - self.t0) % (t[-1] + 3.0)
            i = int(np.searchsorted(t, tt, side="right") - 1); i = max(0, min(i, len(t) - 1))
            fy = float(self.odo["y"][i]) if self.odo.get("y") else 0.0
            return dict(x=float(x[i]), y=self.cam_h + fy, z=float(z[i]), yaw=float(yaw[i]), pitch=float(pitch[i]), floor_y=fy,
                        source=(src[i] if src else "replay"), score=(float(sc[i]) if sc else 1.0), frame=i, replay=True)
        if P is not None:
            t, x, z, yaw, pitch, src, sc = P
            fy = float(self.odo["y"][-1]) if self.odo.get("y") else 0.0
            return dict(x=float(x[-1]), y=self.cam_h + fy, z=float(z[-1]), yaw=float(yaw[-1]), pitch=float(pitch[-1]), floor_y=fy, source="end", score=1.0, frame=len(t) - 1, replay=False)
        m = world.meta
        if m and m["cams"]:
            c = m["cams"][-1]
            return dict(x=c[0], y=c[1], z=c[2], yaw=m["yaws"][-1] if m["yaws"] else 0.0, pitch=m["pitches"][-1] if m["pitches"] else 0.0, source="end", score=1.0, frame=0, replay=False)
        return dict(x=0.0, y=self.cam_h, z=0.0, yaw=0.0, pitch=0.0, source="none", score=0.0, frame=0, replay=False)

    def status(self):
        return dict(mode="replay" if self.replay else "static", keyframes_done=None, backlog=0, note="")

    def path(self):
        P = self._poses()
        if P is None:
            return dict(x=[], z=[], source=[])
        t, x, z, yaw, pitch, src, sc = P
        return dict(x=np.round(x, 3).tolist(), z=np.round(z, 3).tolist(), y=(np.round(self.odo["y"], 3).tolist() if self.odo.get("y") else []), source=src or [])

    def frame_jpeg(self, world: WorldFile):
        """The keyframe nearest Mei's current position."""
        m = world.meta
        if not m or not m["cams"]:
            return None
        p = self.pose(world)
        cams = np.asarray(m["cams"]); i = int(np.argmin(np.hypot(cams[:, 0] - p["x"], cams[:, 2] - p["z"])))
        b = m["bursts"][i] if m["bursts"] else i
        if b not in self._frame_cache:
            f = self.md / "frames" / f"burst_{b:04d}" / "f00.jpg"
            self._frame_cache[b] = f.read_bytes() if f.exists() else None
        return self._frame_cache[b]


class NavFile:
    """maps/<map>/nav_state.npz from nav_live.py -> a gzip'd blob: u32 header length, header json, then float32 cells
    (N x east, up, north), u8 flags (1 main piece, 2 frontier), float32 runs (K x east, north, height, bearing, n),
    float32 path (M x east, up, north).  Re-read when the file changes."""

    def __init__(self, md: Path):
        self.path = Path(md) / "nav_state.npz"; self._mtime = None; self._size = None; self.blob = None; self.version = 0; self.header = {}

    def refresh(self):
        if not self.path.exists():
            return
        st = self.path.stat()
        if self._mtime is not None and st.st_mtime == self._mtime and st.st_size == self._size:
            return
        try:
            z = np.load(self.path)
            cells = z["cells"].astype(np.float32); flags = (z["main"].astype(np.uint8) | (z["front"].astype(np.uint8) << 1)); runs = z["runs"].astype(np.float32).reshape(-1, 5)
            path = z["path"].astype(np.float32).reshape(-1, 3) if "path" in z.files else np.zeros((0, 3), np.float32)
            goal = z["goal"].tolist() if "goal" in z.files else []; note = str(z["note"]) if "note" in z.files else ""
            hdr = dict(n_cells=int(len(cells)), n_runs=int(len(runs)), n_path=int(len(path)), n_kf=int(z["n_kf"]), cam=z["cam"].tolist(), goal=goal, note=note, version=int(st.st_mtime * 10) % 2_000_000_000)
            hj = json.dumps(hdr).encode(); raw = struct.pack("<I", len(hj)) + hj + cells.tobytes() + flags.tobytes() + runs.tobytes() + path.tobytes()
            self.blob = gzip.compress(raw, compresslevel=3); self.header = hdr; self.version = hdr["version"]; self._mtime, self._size = st.st_mtime, st.st_size
        except Exception as e:                                         # half-written: next poll
            print(f"nav state: {e!r}", flush=True)


class PointsFile:
    """maps/<map>/nav_points.npz -> gzip'd blob: u32 header length, header json (n, origin, version, cam, n_kf), then
    int16 positions in cm relative to the origin (N x east, up, north) and u8 colours (N x 3)."""

    def __init__(self, md: Path):
        self.path = Path(md) / "nav_points.npz"; self._mtime = None; self._size = None; self.blob = None; self.version = 0

    def refresh(self):
        if not self.path.exists():
            return
        st = self.path.stat()
        if self._mtime is not None and st.st_mtime == self._mtime and st.st_size == self._size:
            return
        try:
            z = np.load(self.path); pos = z["pos"].astype(np.float32); col = z["col"].astype(np.uint8)
            origin = pos.mean(0) if len(pos) else np.zeros(3, np.float32); q = np.clip(np.round((pos - origin) * 100), -32000, 32000).astype(np.int16)
            hdr = dict(n=int(len(pos)), origin=[float(v) for v in origin], cam=z["cam"].tolist(), n_kf=int(z["n_kf"]), version=int(st.st_mtime * 10) % 2_000_000_000)
            hj = json.dumps(hdr).encode(); raw = struct.pack("<I", len(hj)) + hj + q.tobytes() + col.tobytes()
            self.blob = gzip.compress(raw, compresslevel=3); self.version = hdr["version"]; self._mtime, self._size = st.st_mtime, st.st_size
        except Exception as e:
            print(f"points file: {e!r}", flush=True)


def waypoints_of(md: Path):
    p = Path(md) / "waypoints.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return []
    return []


class MapHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, world: WorldFile, state, map_name: str):
        super().__init__(addr, Handler)
        self.world = world; self.state = state; self.map_name = map_name; self.started = time.time(); self.nav = NavFile(world.md); self.points = PointsFile(world.md)


MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon", ".json": "application/json"}


class Handler(BaseHTTPRequestHandler):
    server: MapHTTPServer

    def log_message(self, fmt, *a):          # quiet: the page polls 3x per second
        if "/api/" not in (a[0] if a else ""):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); srv = self.server
        path = u.path
        if path in ("/", "/index.html"):
            path = "/web/index.html"
        if path.startswith("/web/"):
            f = (WEB_DIR / path[5:]).resolve()
            if WEB_DIR.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            return self._send(200, f.read_bytes(), MIME.get(f.suffix.lower(), "application/octet-stream"))
        if path == "/api/state":
            srv.world.refresh()
            st = srv.state
            try:
                pose = st.pose(srv.world); status = st.status()
            except Exception as e:
                pose = dict(x=0, y=0, z=0, yaw=0, pitch=0, source="error", score=0); status = dict(mode="error", note=str(e))
            m = srv.world.meta or {}
            return self._json(dict(t=time.time(), map=srv.map_name, pose=pose, status=status,
                                   model=dict(version=srv.world.version, n=m.get("n", 0), n_surfaces=m.get("n_surfaces", 0),
                                              n_keyframes=m.get("n_keyframes", 0), area_m2=m.get("area_m2", 0.0)),
                                   path_len=len(st.path()["x"]) if hasattr(st, "path") else 0,
                                   waypoints=(st.waypoints() if hasattr(st, "waypoints") else waypoints_of(srv.world.md)),
                                   uptime=time.time() - srv.started))
        if path == "/api/model":
            srv.world.refresh()
            with srv.world.lock:
                blob, ver = srv.world.blob, srv.world.version
            if not blob:
                return self._send(404, b"no model yet", "text/plain")
            return self._send(200, blob, "application/octet-stream", {"Content-Encoding": "gzip", "X-Model-Version": str(ver)})
        if path == "/api/path":
            p = srv.state.path() if hasattr(srv.state, "path") else dict(x=[], z=[], source=[])
            m = srv.world.meta or {}
            p["cams"] = m.get("cams", []); p["yaws"] = m.get("yaws", []); p["bursts"] = m.get("bursts", [])
            return self._json(p)
        if path == "/api/frame.jpg":
            jpg = srv.state.frame_jpeg(srv.world) if hasattr(srv.state, "frame_jpeg") else None
            if not jpg:
                return self._send(404, b"no frame", "text/plain")
            return self._send(200, jpg, "image/jpeg")
        if path == "/api/waypoints":
            return self._json(srv.state.waypoints() if hasattr(srv.state, "waypoints") else waypoints_of(srv.world.md))
        if path == "/api/nav":
            nav = srv.nav; nav.refresh()
            if nav.blob is None:
                return self._send(204, b"", "application/octet-stream")
            if q.get("v", [""])[0] == str(nav.version):
                return self._send(304, b"", "application/octet-stream")
            return self._send(200, nav.blob, "application/octet-stream", {"Content-Encoding": "gzip", "X-Nav-Version": str(nav.version)})
        if path == "/api/nav/goal":
            gp = Path(srv.world.md) / "nav_goal.json"
            return self._json(json.loads(gp.read_text()) if gp.exists() else {})
        if path == "/api/points":
            pf = srv.points; pf.refresh()
            if pf.blob is None:
                return self._send(204, b"", "application/octet-stream")
            if q.get("v", [""])[0] == str(pf.version):
                return self._send(304, b"", "application/octet-stream")
            return self._send(200, pf.blob, "application/octet-stream", {"Content-Encoding": "gzip", "X-Points-Version": str(pf.version)})
        if path.startswith("/api/work/") and hasattr(srv.state, "work_claim"):
            if path == "/api/work/claim":
                job = srv.state.work_claim(q.get("worker", ["?"])[0])
                if job is None:
                    return self._send(204, b"", "text/plain")
                return self._json(job)
            if path == "/api/work/file":
                data = srv.state.work_file(q.get("path", [""])[0])
                if data is None:
                    return self._send(404, b"no such file", "text/plain")
                return self._send(200, data, "application/octet-stream")
            if path == "/api/work/status":
                return self._json(srv.state.work_status())
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query); srv = self.server
        n = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(n) if n else b""
        if u.path == "/api/odo/hint" and hasattr(srv.state, "odo_hint"):
            try:
                return self._json(srv.state.odo_hint(json.loads(body.decode() or "{}")))
            except Exception as e:
                return self._json(dict(ok=False, error=repr(e)), 400)
        if u.path == "/api/nav/goal":
            gp = Path(srv.world.md) / "nav_goal.json"
            try:
                g = json.loads(body.decode() or "{}")
                if g and "east" in g and "north" in g:
                    rec = dict(east=float(g["east"]), north=float(g["north"]), height=(float(g["height"]) if g.get("height") is not None else None), t=time.time())
                    for k in ("from_east", "from_north", "from_y"):
                        if g.get(k) is not None:
                            rec[k] = float(g[k])
                    txt = json.dumps(rec); tmp = gp.with_suffix(".tmp")
                    for attempt in range(6):                                                  # the planner may be reading the file this instant (Windows)
                        try:
                            tmp.write_text(txt); tmp.replace(gp); break
                        except PermissionError:
                            time.sleep(0.05)
                    else:
                        gp.write_text(txt)
                    return self._json(dict(ok=True, goal=g))
                if gp.exists():
                    gp.unlink()
                return self._json(dict(ok=True, goal=None))
            except Exception as e:
                return self._json(dict(ok=False, error=repr(e)), 400)
        if u.path == "/api/work/result" and hasattr(srv.state, "work_result"):
            try:
                meta = {k: v[0] for k, v in q.items()}
                for key in ("stereo_mtime", "seconds"):
                    if key in meta and meta[key] not in ("", "None"):
                        meta[key] = float(meta[key])
                    else:
                        meta.pop(key, None)
                for key in ("n_planes", "n_stereo"):
                    if key in meta:
                        meta[key] = int(meta[key])
                r = srv.state.work_result(int(q["k"][0]), q.get("worker", ["?"])[0], meta, body)
                return self._json(r)
            except Exception as e:
                return self._json(dict(ok=False, error=repr(e)), 400)
        return self._send(404, b"not found", "text/plain")


def lan_addresses():
    out = []
    try:
        host = socket.gethostname()
        for info in socket.getaddrinfo(host, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in out:
                out.append(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]; s.close()
        if ip not in out:
            out.insert(0, ip)
    except Exception:
        pass
    return out


def serve(md: Path, state, map_name: str, port: int = 8765, host: str = "0.0.0.0", background=False):
    world = WorldFile(md)
    srv = MapHTTPServer((host, port), world, state, map_name)
    addrs = lan_addresses()
    print(f"map_server: http://localhost:{port}/" + "".join(f"   http://{a}:{port}/" for a in addrs), flush=True)
    if background:
        th = threading.Thread(target=srv.serve_forever, daemon=True, name="map_server"); th.start()
        return srv
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow3_stream"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--replay", action="store_true", help="Mei walks odometry.json again in real time (looping) instead of standing at the end")
    ap.add_argument("--cam-h", type=float, default=None)
    args = ap.parse_args()
    md = Path(args.maps_dir) / args.map
    if not (md / "planes_world.npz").exists():
        print(f"warning: {md / 'planes_world.npz'} does not exist yet; serving an empty map until it appears", flush=True)
    serve(md, ReplayState(md, replay=args.replay, cam_h=args.cam_h), args.map, args.port, args.host)


if __name__ == "__main__":
    main()
