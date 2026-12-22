#!/usr/bin/env python3
"""A CT scan of the map: a top-down view of only what lies within a thin horizontal slab, the altitude on the wheel.

Takes the owned-points world (splat_mesh --raw-points), any mesh .ply (its vertices) or a splat export
(splat_export / binarised_*.ply: Gaussian centres, colours from the SH constant term, sizes from the scales).
Everything goes to the GPU once; the slab is a shader test, so scrolling is instant whatever the size.

Controls: wheel moves the altitude (shift: 5x) · drag pans · + and - zoom (or ctrl + wheel) · [ and ] thin and
thicken the slab · P plays the altitude upward · R resets · Esc quits.  East is right, north is up (the files are
mirrored for the fly viewers; this undoes it).  --shot <file.jpg> renders one frame and exits.

  py -3.12 slice_view.py D:\\maps\\kr5_redo2\\mesh\\kr5_owned_points.ply --alt 1.0 --thick 0.3
  py -3.12 slice_view.py D:\\maps\\kr5_redo2\\splat\\binarised_0.5.ply --alt 1.0
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

VERT = """
#version 330
uniform vec2 centre; uniform float ppm; uniform vec2 half_px; uniform float alt; uniform float thick; uniform float psize;
in vec3 in_pos; in vec3 in_col; in float in_size;
out vec3 v_col; out float v_y;
void main() {
    float east = -in_pos.x; float north = in_pos.z; v_y = in_pos.y; v_col = in_col;
    vec2 p = (vec2(east, north) - centre) * ppm / half_px;
    float z = clamp((alt - in_pos.y) / max(thick, 1e-3), -1.0, 1.0);          // higher points draw on top
    gl_Position = vec4(p, z * 0.5, 1.0);
    gl_PointSize = clamp(max(in_size, psize) * ppm, 1.0, 40.0);
}
"""
FRAG = """
#version 330
uniform float alt; uniform float thick;
in vec3 v_col; in float v_y; out vec4 f_col;
void main() {
    if (abs(v_y - alt) > 0.5 * thick) discard;
    f_col = vec4(v_col, 1.0);
}
"""


def read_any_ply(path):
    """Vertices of any binary little-endian ply: positions, colours (uchar rgb, or SH f_dc_*), a size per point (from a splat's scales, else 0)."""
    raw = open(path, "rb").read(); i = raw.index(b"end_header\n") + 11; hdr = raw[:i].decode()
    nv = 0; props = []; cur = None
    for line in hdr.split("\n"):
        w = line.split()
        if not w:
            continue
        if w[0] == "element":
            cur = w[1]; nv = int(w[2]) if cur == "vertex" else nv
        elif w[0] == "property" and cur == "vertex" and w[1] != "list":
            props.append((w[2], {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1", "double": "<f8", "int": "<i4"}[w[1]]))
    dt = np.dtype(props); V = np.frombuffer(raw[i:i + nv * dt.itemsize], dtype=dt)
    P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float32)
    names = {p[0] for p in props}
    if "red" in names:
        C = np.stack([V["red"], V["green"], V["blue"]], 1).astype(np.float32) / 255.0
    elif "f_dc_0" in names:
        C = (0.5 + 0.28209479177387814 * np.stack([V["f_dc_0"], V["f_dc_1"], V["f_dc_2"]], 1)).clip(0, 1).astype(np.float32)
    else:
        C = np.full((nv, 3), 0.7, np.float32)
    size = np.exp(np.stack([V["scale_0"], V["scale_1"], V["scale_2"]], 1)).mean(1).astype(np.float32) * 2 if "scale_0" in names else np.zeros(nv, np.float32)
    return P, C, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("--alt", type=float, default=1.0, help="starting altitude (map y, metres; the start's floor is 0)")
    ap.add_argument("--thick", type=float, default=0.3, help="slab thickness (m)"); ap.add_argument("--ppm", type=float, default=12.0, help="pixels per metre at the start")
    ap.add_argument("--point-size", type=float, default=0.12, help="point footprint in metres for files without sizes")
    ap.add_argument("--size", default="1600x1000"); ap.add_argument("--shot", default=None)
    a = ap.parse_args()
    import glfw, moderngl
    W, H = (int(v) for v in a.size.split("x")); t0 = time.time()
    P, C, S = read_any_ply(a.ply); n = len(P); print(f"{n:,} points read in {time.time() - t0:.1f}s; y {P[:, 1].min():.1f}..{P[:, 1].max():.1f} m", flush=True)
    east = -P[:, 0]; north = P[:, 2]; c0 = np.array([np.median(east), np.median(north)], np.float32)
    if not glfw.init():
        sys.exit("glfw failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3); glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    if a.shot:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    win = glfw.create_window(W, H, "slice", None, None); glfw.make_context_current(win); glfw.swap_interval(1)
    ctx = moderngl.create_context(); ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    vao = ctx.vertex_array(prog, [(ctx.buffer(P.tobytes()), "3f", "in_pos"), (ctx.buffer(C.tobytes()), "3f", "in_col"), (ctx.buffer(S.tobytes()), "1f", "in_size")])
    st = dict(alt=a.alt, thick=a.thick, ppm=a.ppm, centre=c0.copy(), drag=None, play=False)
    def on_scroll(w, dx, dy):
        if glfw.get_key(w, glfw.KEY_LEFT_CONTROL) == glfw.PRESS:
            st["ppm"] = max(0.5, min(400.0, st["ppm"] * (1.15 ** dy)))
        else:
            st["alt"] += dy * (0.5 if glfw.get_key(w, glfw.KEY_LEFT_SHIFT) == glfw.PRESS else 0.1)
    def on_key(w, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE: glfw.set_window_should_close(w, True)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD): st["ppm"] = min(400.0, st["ppm"] * 1.3)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT): st["ppm"] = max(0.5, st["ppm"] / 1.3)
        elif key == glfw.KEY_LEFT_BRACKET: st["thick"] = max(0.02, st["thick"] / 1.4)
        elif key == glfw.KEY_RIGHT_BRACKET: st["thick"] = min(50.0, st["thick"] * 1.4)
        elif key == glfw.KEY_P: st["play"] = not st["play"]
        elif key == glfw.KEY_R: st.update(alt=a.alt, thick=a.thick, ppm=a.ppm, centre=c0.copy())
    def on_button(w, b, action, mods):
        st["drag"] = glfw.get_cursor_pos(w) if (b == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS) else None
    def on_move(w, x, y):
        if st["drag"] is not None:
            x0, y0 = st["drag"]; st["centre"] = st["centre"] - np.array([(x - x0), -(y - y0)], np.float32) / st["ppm"]; st["drag"] = (x, y)
    glfw.set_scroll_callback(win, on_scroll); glfw.set_key_callback(win, on_key); glfw.set_mouse_button_callback(win, on_button); glfw.set_cursor_pos_callback(win, on_move)
    last = time.time(); t_title = 0.0
    while not glfw.window_should_close(win):
        now = time.time(); dt = now - last; last = now
        if st["play"]:
            st["alt"] += 0.5 * dt
        fw, fh = glfw.get_framebuffer_size(win); ctx.viewport = (0, 0, fw, fh)
        prog["centre"].value = (float(st["centre"][0]), float(st["centre"][1])); prog["ppm"].value = st["ppm"]; prog["half_px"].value = (fw / 2, fh / 2)
        prog["alt"].value = st["alt"]; prog["thick"].value = st["thick"]; prog["psize"].value = a.point_size
        ctx.clear(0.03, 0.03, 0.04); vao.render(moderngl.POINTS)
        if a.shot:
            from PIL import Image
            Image.frombytes("RGB", (fw, fh), ctx.screen.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM).save(a.shot, quality=92); print("->", a.shot); break
        glfw.swap_buffers(win); glfw.poll_events()
        if now - t_title > 0.2:
            t_title = now; glfw.set_window_title(win, f"{os.path.basename(a.ply)}   altitude {st['alt']:+.2f} m   slab {st['thick']:.2f} m   {st['ppm']:.1f} px/m   centre east {st['centre'][0]:.1f} north {st['centre'][1]:.1f}{'   playing' if st['play'] else ''}")
    glfw.terminate()


if __name__ == "__main__":
    main()
