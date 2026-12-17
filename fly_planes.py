#!/usr/bin/env python3
"""Fly through the plane world of a passive capture (pygame + OpenGL).

  py -3.12 fly_planes.py --map kingsrow2
  py -3.12 fly_planes.py --map kingsrow2 --screenshot shot.png --pos 0,1.6,0 --yaw 20 --pitch 0

Loads maps/<map>/planes_world.npz from plane_model.py.

  mouse        look (the window grabs the pointer; Esc releases/quits)
  W A S D      move along the view / sideways      Space / C   up / down
  Shift        4x speed        scroll   change speed
  1 .. 9, 0    jump to the camera of burst 1..10 (0 = burst 10), looking as it did
  R            back to spawn, looking north
  M            colour: frame colours / one colour per surface / one per burst
  [ / ]        show one burst at a time (cycle)     backslash  show all bursts again
  L            outlines on the tiles        B  back-face culling        P  path and cameras
  F            fog on/off                   H  print the pose to the console
  Esc          quit

World: x east, y up, z north, spawn floor at y = 0, eye at 1.6 m.
"""
from __future__ import annotations

import argparse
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plane_view import PALETTE


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect; m[1, 1] = f
    m[2, 2] = (far + near) / (near - far); m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def view_matrix(pos, yaw, pitch):
    """World (x east, y up, z north) → eye.  yaw: right turn positive from
    north; pitch up positive.  OpenGL looks down −z, so north (+z world)
    must map to −z eye for yaw = 0."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = np.array([sy * cp, sp, cy * cp])
    right = np.array([cy, 0.0, -sy])
    up = np.cross(fwd, right)            # +y for a level camera
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = right; m[1, :3] = up; m[2, :3] = -fwd
    m[:3, 3] = -m[:3, :3] @ np.asarray(pos, np.float64)
    return m


def shade(quads, cols):
    """Bake a little directional light into the colours so slanted surfaces read."""
    e1 = quads[:, 1] - quads[:, 0]; e2 = quads[:, 3] - quads[:, 0]
    n = np.cross(e1, e2); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    light = np.array([0.3, 0.8, -0.5]); light /= np.linalg.norm(light)
    k = 0.65 + 0.35 * np.abs(n @ light)
    return np.clip(cols.astype(np.float32) * k[:, None], 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2"); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--window", default="1280x720")
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--pos", default=None, help="start x,y,z (default spawn 0,1.6,0)")
    ap.add_argument("--yaw", type=float, default=0.0); ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=3.0, help="m/s")
    ap.add_argument("--screenshot", default=None, metavar="PNG", help="render one frame off-screen and exit")
    ap.add_argument("--mode", type=int, default=0, help="colour mode at start: 0 frame, 1 surface, 2 burst")
    ap.add_argument("--only-burst", type=int, default=None, help="start showing a single burst")
    ap.add_argument("--no-fog", action="store_true", help="start with fog off (it fades everything out beyond 60 m, so overhead views need this)")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    z = np.load(md / "planes_world.npz")
    quads = z["quads"].astype(np.float32); cols = z["cols"]; gid = z["gid"]; bursts = z["burst"]
    cams = z["cams"]; yaws = z["yaws"]; pitches = z["pitches"]
    n_q = len(quads)
    modes_all = [shade(quads, cols), shade(quads, PALETTE[gid % len(PALETTE)]), shade(quads, PALETTE[bursts % len(PALETTE)])]
    burst_ids = sorted(int(b) for b in np.unique(bursts))
    print(f"{n_q:,} tiles, {len(np.unique(gid))} surfaces, {len(cams)} cameras")
    sel = {"burst": args.only_burst}          # None = all bursts, else one burst id

    def arrays():
        m = np.ones(n_q, bool) if sel["burst"] is None else (bursts == sel["burst"])
        q = quads[m]
        return (q.reshape(-1, 3), [np.repeat(mm[m], 4, axis=0).astype(np.uint8) for mm in modes_all],
                np.stack([q, np.roll(q, -1, axis=1)], 2).reshape(-1, 3).astype(np.float32))

    verts, colour_arrays, edges = arrays()

    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    from OpenGL import GL
    pygame.init()
    W, H = (int(v) for v in args.window.lower().split("x"))
    try:
        pygame.display.set_mode((W, H), pygame.OPENGL | pygame.DOUBLEBUF)
    except pygame.error:
        if not args.screenshot:
            raise
        # no off-screen GL on this platform (Windows): use a real window briefly
        pygame.display.quit(); os.environ.pop("SDL_VIDEODRIVER", None); pygame.display.init()
        pygame.display.set_mode((W, H), pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption(f"fly · {args.map}")
    GL.glEnable(GL.GL_DEPTH_TEST); GL.glDisable(GL.GL_CULL_FACE)
    GL.glClearColor(0.09, 0.09, 0.12, 1.0)
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY); GL.glEnableClientState(GL.GL_COLOR_ARRAY)
    GL.glFogi(GL.GL_FOG_MODE, GL.GL_LINEAR); GL.glFogf(GL.GL_FOG_START, 25.0); GL.glFogf(GL.GL_FOG_END, 60.0)
    GL.glFogfv(GL.GL_FOG_COLOR, (0.09, 0.09, 0.12, 1.0))

    pos = np.array([float(v) for v in args.pos.split(",")]) if args.pos else np.array([0.0, 1.6, 0.0])
    yaw, pitch = math.radians(args.yaw), math.radians(args.pitch)
    mode = args.mode % 3; outlines = False; cull = False; show_path = True; fog = not args.no_fog; speed = args.speed
    proj = perspective(args.fov, W / H, 0.05, 500.0)
    path = np.array([[c[0], c[1], c[2]] for c in cams], np.float32)

    def draw():
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glMatrixMode(GL.GL_PROJECTION); GL.glLoadMatrixf(proj.T)
        GL.glMatrixMode(GL.GL_MODELVIEW); GL.glLoadMatrixf(view_matrix(pos, yaw, pitch).T)
        (GL.glEnable if fog else GL.glDisable)(GL.GL_FOG)
        (GL.glEnable if cull else GL.glDisable)(GL.GL_CULL_FACE)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, verts); GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, colour_arrays[mode])
        GL.glDrawArrays(GL.GL_QUADS, 0, len(verts))
        if outlines:
            GL.glDisableClientState(GL.GL_COLOR_ARRAY); GL.glColor3f(0.05, 0.05, 0.06)
            GL.glEnable(GL.GL_POLYGON_OFFSET_LINE); GL.glPolygonOffset(-1.0, -1.0)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, edges); GL.glDrawArrays(GL.GL_LINES, 0, len(edges))
            GL.glDisable(GL.GL_POLYGON_OFFSET_LINE); GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        if show_path and len(path) > 1:
            GL.glDisableClientState(GL.GL_COLOR_ARRAY); GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glColor3f(1.0, 0.69, 0.19); GL.glLineWidth(2.0)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, path); GL.glDrawArrays(GL.GL_LINE_STRIP, 0, len(path))
            GL.glPointSize(7.0); GL.glDrawArrays(GL.GL_POINTS, 0, len(path))
            GL.glEnable(GL.GL_DEPTH_TEST); GL.glEnableClientState(GL.GL_COLOR_ARRAY)

    if args.screenshot:
        draw(); GL.glFinish()
        buf = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)[::-1]
        import cv2
        cv2.imwrite(args.screenshot, cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); print(f"wrote {args.screenshot}")
        pygame.quit(); return

    pygame.event.set_grab(True); pygame.mouse.set_visible(False)
    clock = pygame.time.Clock()
    running = True
    while running:
        dt = clock.tick(120) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_m: mode = (mode + 1) % 3
                elif ev.key == pygame.K_l: outlines = not outlines
                elif ev.key == pygame.K_b: cull = not cull
                elif ev.key == pygame.K_p: show_path = not show_path
                elif ev.key == pygame.K_f: fog = not fog
                elif ev.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    step = 1 if ev.key == pygame.K_RIGHTBRACKET else -1
                    cur = burst_ids.index(sel["burst"]) if sel["burst"] in burst_ids else (-1 if step > 0 else 0)
                    sel["burst"] = burst_ids[(cur + step) % len(burst_ids)]
                    verts, colour_arrays, edges = arrays()
                    print(f"showing burst {sel['burst']} only  ([ ] cycle, \\ all)")
                elif ev.key == pygame.K_BACKSLASH:
                    sel["burst"] = None; verts, colour_arrays, edges = arrays(); print("showing all bursts")
                elif ev.key == pygame.K_h:
                    print(f"pos {pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}  yaw {math.degrees(yaw):.1f}  pitch {math.degrees(pitch):.1f}")
                elif ev.key == pygame.K_r:
                    pos = np.array([0.0, 1.6, 0.0]); yaw = pitch = 0.0
                elif pygame.K_0 <= ev.key <= pygame.K_9:
                    i = (ev.key - pygame.K_1) % 10          # 1..9 -> 0..8, 0 -> 9
                    if i < len(cams):
                        pos = cams[i].astype(float).copy(); yaw = float(yaws[i]); pitch = float(pitches[i])
            elif ev.type == pygame.MOUSEMOTION:
                dx, dy = ev.rel
                yaw += dx * 0.0025; pitch = float(np.clip(pitch - dy * 0.0025, -1.5, 1.5))
            elif ev.type == pygame.MOUSEWHEEL:
                speed = float(np.clip(speed * (1.25 ** ev.y), 0.2, 50))
        keys = pygame.key.get_pressed()
        v = speed * (4.0 if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else 1.0) * dt
        fwd = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
        right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
        if keys[pygame.K_w]: pos += fwd * v
        if keys[pygame.K_s]: pos -= fwd * v
        if keys[pygame.K_d]: pos += right * v
        if keys[pygame.K_a]: pos -= right * v
        if keys[pygame.K_SPACE]: pos[1] += v
        if keys[pygame.K_c]: pos[1] -= v
        draw()
        pygame.display.flip()
        pygame.display.set_caption(f"fly · {args.map}  x{pos[0]:.1f} y{pos[1]:.1f} z{pos[2]:.1f}  yaw {math.degrees(yaw):.0f}°  "
                                   f"{['frame colours', 'per surface', 'per burst'][mode]}  speed {speed:.1f} m/s"
                                   + (f"  burst {sel['burst']} only" if sel["burst"] is not None else ""))
    pygame.quit()


if __name__ == "__main__":
    main()
