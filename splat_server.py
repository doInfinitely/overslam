#!/usr/bin/env python3
"""Serve the splat viewer (web/splat.html) and a maps directory's .ply exports on the LAN.

Static files come from --root (D:\\maps on the game box: every map's splat/ folder), the page and its libraries from
this repo's web/ folder under /viewer/.  /api/splats lists every .ply under the root with its size and whether a
camera path (.cams.json, written by splat_export.py) lies beside it.  The two cross-origin-isolation headers let the
browser sort the Gaussians in shared memory, which is the difference between a smooth fly-through and a stutter.

  py -3.12 splat_server.py --root D:\\maps --port 8780        ->  http://<host>:8780/
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

WEB = Path(__file__).resolve().parent / "web"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
                      ".ply": "application/octet-stream", ".splat": "application/octet-stream", ".ksplat": "application/octet-stream", ".html": "text/html", ".wasm": "application/wasm"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin"); self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache"); super().end_headers()

    def translate_path(self, path):
        p = unquote(urlparse(path).path)
        if p.startswith("/viewer/"):
            f = (WEB / p[len("/viewer/"):]).resolve()
            return str(f) if WEB.resolve() in f.parents else str(WEB / "nope")
        return super().translate_path(path)

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            self.send_response(302); self.send_header("Location", "/viewer/splat.html"); self.end_headers(); return
        if p == "/api/meshes":
            root = Path(self.directory); out = []
            for f in sorted(root.rglob("*.ply")):
                if len(f.relative_to(root).parts) > 4:
                    continue
                with open(f, "rb") as fh:
                    h = fh.read(4096)
                if b"element face" not in h or b"f_dc_0" in h:
                    continue
                rel = f.relative_to(root).as_posix(); out.append(dict(map=f.relative_to(root).parts[0], name=f.name, url="/" + rel, size=f.stat().st_size, mtime=int(f.stat().st_mtime)))
            body = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if p == "/api/splats":
            root = Path(self.directory); out = []
            for f in sorted(root.rglob("*.ply")):
                if len(f.relative_to(root).parts) > 4:
                    continue
                with open(f, "rb") as fh:                                   # only Gaussian plys (a plane world's .ply has no f_dc_0)
                    if b"f_dc_0" not in fh.read(4096):
                        continue
                rel = f.relative_to(root).as_posix()
                out.append(dict(map=f.relative_to(root).parts[0], name=f.name, url="/" + rel, size=f.stat().st_size, mtime=int(f.stat().st_mtime),
                                cams=f.with_suffix("").with_suffix(".cams.json").exists() or Path(str(f)[:-4] + ".cams.json").exists()))
            body = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        return super().do_GET()

    def do_POST(self):
        """/api/shot: the page posts a JPEG of its canvas (test mode ?shot=1); written as <root>/_viewer_shot.jpg."""
        if urlparse(self.path).path != "/api/shot":
            self.send_response(404); self.end_headers(); return
        n = int(self.headers.get("Content-Length", "0")); body = self.rfile.read(n)
        if body.startswith(b"data:"):
            import base64; body = base64.b64decode(body.split(b",", 1)[1])
        (Path(self.directory) / "_viewer_shot.jpg").write_bytes(body)
        self.send_response(204); self.end_headers()

    def log_message(self, fmt, *args):
        line = fmt % args
        if "/api/" not in line:
            sys.stderr.write("%s %s\n" % (self.address_string(), line))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--port", type=int, default=8780); ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    srv = http.server.ThreadingHTTPServer((a.host, a.port), functools.partial(Handler, directory=str(Path(a.root).resolve())))
    print(f"splat viewer: http://{a.host}:{a.port}/  (files from {Path(a.root).resolve()}, page from {WEB})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
