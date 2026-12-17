#!/usr/bin/env python3
"""Remote plane worker: pulls keyframes from a running live_map.py over HTTP, runs the
same stereo + plane work (planes_work.py) and posts the results back, so a spare machine
takes the per-keyframe load off the gaming PC.

  ~/overslam-venv/bin/python planes_remote.py --server http://192.168.4.70:8765 --workers 14

Needs numpy, scipy and OpenCV (with SIFT) and the overslam sources next to it; no GPU, no
torch.  Each worker process keeps its own mirror of the files it touched under --cache/<map>/<worker>
(its own: with one shared mirror, a worker's cleanup deleted frames a neighbour was still reading).
Stops with Ctrl-C, or on its own when the server says the mapping finished."""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def http(url, data=None, timeout=60):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if data is not None:
        req.add_header("Content-Type", "application/zip")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def worker_main(idx, args):
    import planes_work as PW
    name = f"{args.name or socket.gethostname()}-{idx}"
    base = args.server.rstrip("/")
    cache_root = Path(os.path.expanduser(args.cache))
    kw = None; md = None; cur_map = None; have = set(); n_done = 0; unreachable_since = None
    while True:
        try:
            st, body = http(f"{base}/api/work/claim?worker={urllib.parse.quote(name)}", timeout=20)
            unreachable_since = None
        except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
            unreachable_since = unreachable_since or time.time()
            if time.time() - unreachable_since > args.give_up:
                print(f"[{name}] server gone for {args.give_up:.0f} s; {n_done} keyframes done here, exiting", flush=True); return
            if idx == 0:
                print(f"[{name}] server unreachable ({e}); retrying", flush=True)
            time.sleep(5); continue
        if st == 204 or not body:
            try:
                _, sb = http(f"{base}/api/work/status", timeout=20)
                if json.loads(sb).get("finished"):
                    print(f"[{name}] mapping finished; {n_done} keyframes done here", flush=True); return
            except Exception:
                pass
            time.sleep(args.poll); continue
        job = json.loads(body)
        k = int(job["k"]); t0 = time.time()
        try:
            if md is None or cur_map != job["map"]:
                cur_map = job["map"]; md = cache_root / cur_map / name
                (md / "frames").mkdir(parents=True, exist_ok=True); (md / "planes_cache").mkdir(exist_ok=True)
                have = set(); kw = None
                for f in ("masks.npz", "calibration.json", "floor_speed.json"):
                    try:
                        _, data = http(f"{base}/api/work/file?path={f}"); (md / f).write_bytes(data)
                    except urllib.error.HTTPError:
                        pass
            # fresh poses every job (the file grows), the keyframe and the partners it is matched with
            for attempt in range(3):          # the server serves the poses from memory now; an older server could hand out a half-written file
                _, data = http(f"{base}/api/work/file?path=burst_poses.npy"); (md / "burst_poses.npy").write_bytes(data)
                try:
                    poses = np.load(md / "burst_poses.npy").astype(np.float64); break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.0)
            partners = [int(j) for j in job.get("partners", job.get("prev", []))]
            for j in [k] + partners:
                d = md / "frames" / f"burst_{j:04d}"; d.mkdir(exist_ok=True)
                for f in ("f00.jpg", "depth.npz") if j == k else ("f00.jpg",):
                    if (d / f).exists():          # per file: a keyframe fetched as a partner has its image but not its depth
                        continue
                    _, data = http(f"{base}/api/work/file?path=frames/burst_{j:04d}/{f}", timeout=120); (d / f).write_bytes(data)
                have.add(j)
            if kw is None:
                kw = PW.KeyframeWorker(md, job["cam_h"], job["fov"], job["span"], cv_threads=args.cv_threads)
            r = kw.run(k, poses, partners=partners)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                cp = PW.cache_path(md, k)
                if cp.exists():
                    zf.write(cp, "cache.npz")
                sp = PW.stereo_path(md, k)
                if sp.exists():
                    zf.write(sp, "stereo.npz")
            qs = urllib.parse.urlencode(dict(k=k, worker=name, n_planes=r["n_planes"], n_stereo=r["n_stereo"], seconds=f"{r['seconds']:.1f}",
                                             stereo_mtime=("" if r["stereo_mtime"] is None else repr(r["stereo_mtime"]))))
            st2, rb = http(f"{base}/api/work/result?{qs}", data=buf.getvalue(), timeout=120)
            n_done += 1
            print(f"[{name}] keyframe {k}: {r['n_planes']} planes, {r['n_stereo']} stereo points, {r['seconds']:.0f}s work, {time.time() - t0 - r['seconds']:.1f}s transfer"
                  + ("" if st2 == 200 else f"  (server said {st2}: {rb[:80]!r})"), flush=True)
            # keep the mirror small: partners are picked by place up to 80 keyframes back, so keep that window
            for j in sorted(have):
                if j < k - 90:
                    for f in ("f00.jpg", "depth.npz"):
                        try:
                            (md / "frames" / f"burst_{j:04d}" / f).unlink()
                        except FileNotFoundError:
                            pass
                    have.discard(j)
        except Exception as e:
            print(f"[{name}] keyframe {k} failed: {e!r}", flush=True)
            try:
                qs = urllib.parse.urlencode(dict(k=k, worker=name, failed=1, error=repr(e)[:200]))
                http(f"{base}/api/work/result?{qs}", data=b"", timeout=30)
            except Exception:
                pass
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="live_map.py's viewer address, e.g. http://192.168.4.70:8765")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--cache", default="~/overslam_cache")
    ap.add_argument("--name", default=None, help="worker name prefix (default: this host's name)")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between asks when nothing is pending")
    ap.add_argument("--cv-threads", type=int, default=1, help="OpenCV threads per worker (the work is one keyframe per process)")
    ap.add_argument("--give-up", type=float, default=180.0, help="exit when the server has been unreachable this many seconds (live_map.py quit)")
    args = ap.parse_args()
    print(f"planes_remote: {args.workers} workers -> {args.server}", flush=True)
    procs = [mp.Process(target=worker_main, args=(i, args), daemon=True) for i in range(args.workers)]
    for p in procs:
        p.start()
    try:
        while any(p.is_alive() for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    mp.freeze_support()
    main()
