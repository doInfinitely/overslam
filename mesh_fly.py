#!/usr/bin/env python3
"""Fly through a mesh (splat_mesh.py's .ply) in a native window: numpy reads the file, the arrays go straight to the
GPU, so the 18-million-triangle map opens in seconds.  Windows: py -3.12 mesh_fly.py D:\\maps\\kr5_redo2\\mesh\\kr5_splatdepth.ply

Controls: drag the mouse to look · W A S D move · Q E down / up · shift fast · scroll changes speed · R back to the
capture's first frame · [ and ] step along the capture's path · L lit / unlit · Esc quits.  The title bar shows where
you are in the map's frame (east, up, north).  --shot <file.jpg> renders one frame off-screen and exits (a test).
--evolve <dir> scrubs mesh_evolve.py's snapshots: , and . step, P plays, Home / End jump, and new snapshots are picked
up every two seconds while the run is still writing them.  --fuse <threshold> runs mesh_fuse.py's polygon fusion in
the background (snapshots beside the .ply) and scrubs its iterations the same way; C colours by polygon.

Needs: pip install moderngl glfw numpy pillow
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

VERT = """
#version 330
uniform mat4 mvp; uniform float psize;
in vec3 in_pos; in vec3 in_col;
out vec3 v_pos; out vec3 v_col;
void main() { v_pos = in_pos; v_col = in_col; gl_Position = mvp * vec4(in_pos, 1.0); gl_PointSize = clamp(psize * 40.0 / max(gl_Position.w, 0.1), 1.0, 12.0); }
"""
FRAG = """
#version 330
uniform int lit; uniform vec3 light;
in vec3 v_pos; in vec3 v_col;
out vec4 f_col;
void main() {
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    float s = lit == 1 ? 0.55 + 0.45 * abs(dot(n, light)) : 1.0;
    f_col = vec4(v_col * s, 1.0);
}
"""
FRAG_PTS = """
#version 330
in vec3 v_col; in vec3 v_pos; out vec4 f_col;
void main() { f_col = vec4(v_col, 1.0); }
"""


def read_ply(path):
    raw = open(path, "rb").read(); i = raw.index(b"end_header\n") + 11; hdr = raw[:i].decode()
    nv = int(hdr.split("element vertex ")[1].split()[0]); nf = int(hdr.split("element face ")[1].split()[0])
    props = []; cur = None
    for line in hdr.split("\n"):
        w = line.split()
        if w and w[0] == "element":
            cur = w[1]
        elif w and w[0] == "property" and cur == "vertex" and w[1] != "list":
            props.append((w[2], {"float": "<f4", "uchar": "u1", "int": "<i4", "double": "<f8"}[w[1]]))
    vdt = np.dtype(props); vert = np.frombuffer(raw[i:i + nv * vdt.itemsize], dtype=vdt)
    face = np.frombuffer(raw[i + nv * vdt.itemsize:i + nv * vdt.itemsize + nf * 13], dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
    P = np.stack([vert["x"], vert["y"], vert["z"]], 1).astype(np.float32); C = np.stack([vert["red" if "red" in vdt.names else "r"], vert["green" if "green" in vdt.names else "g"], vert["blue" if "blue" in vdt.names else "b"]], 1).astype(np.float32) / 255.0
    T = np.stack([face["a"], face["b"], face["c"]], 1).astype(np.uint32)
    return P, C, T


def perspective(hfov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(hfov_deg) / 2); fy = f * aspect
    return np.array([[f, 0, 0, 0], [0, fy, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]], np.float32)


def view_matrix(pos, yaw, pitch):
    """Camera looks along -z when yaw = 0 (three.js convention used by the web pages): forward = (-sin yaw cos p, sin p, -cos yaw cos p)."""
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    f = np.array([-sy * cp, sp, -cy * cp]); r = np.array([cy, 0.0, -sy]); u = np.cross(r, f)
    M = np.eye(4, dtype=np.float32); M[0, :3] = r; M[1, :3] = u; M[2, :3] = -f; M[:3, 3] = -M[:3, :3] @ np.asarray(pos, np.float64)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("--size", default="1920x1080"); ap.add_argument("--shot", default=None, help="render one frame to this file and exit")
    ap.add_argument("--frame", type=int, default=0, help="start at this frame of the capture's path")
    ap.add_argument("--pose", default=None, help="start at east,north,height,heading_deg,pitch_deg instead (map frame: heading 0 = north, 90 = east)")
    ap.add_argument("--evolve", default=None, help="a mesh_evolve.py output dir: scrub its step_NNNN.npy snapshots"); ap.add_argument("--step", type=int, default=-1, help="with --evolve: start at this snapshot index (-1: the latest)")
    ap.add_argument("--fuse", type=float, default=None, help="polygon fusion threshold (cosine between normals, e.g. 0.95): run mesh_fuse.py in the background and scrub its iterations"); ap.add_argument("--fuse-iters", type=int, default=20)
    ap.add_argument("--by-polygon", action="store_true", help="start coloured by polygon (C toggles)")
    ap.add_argument("--point-size", type=float, default=0.06, help="for a file with no faces (points): size at 1 m distance, in a unit where 0.06 is about one pixel per 15 cm point at 10 m")
    a = ap.parse_args()
    import glfw, moderngl
    W, H = (int(v) for v in a.size.split("x"))
    t0 = time.time(); P, C, T = read_ply(a.ply); print(f"{len(P):,} vertices, {len(T):,} triangles read in {time.time() - t0:.1f}s", flush=True)
    cj = a.ply[:-4] + ".cams.json"; cams = json.load(open(cj)) if os.path.exists(cj) else None
    if a.fuse is not None:
        import threading
        a.evolve = a.ply[:-4] + f"_fuse_{a.fuse:.3f}"
        if not os.path.exists(os.path.join(a.evolve, "meta.json")) or len([f for f in os.listdir(a.evolve) if f.startswith("step_")]) < 2:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mesh_fuse
            threading.Thread(target=mesh_fuse.run, args=(P, T.astype(np.int64), a.fuse, a.evolve, a.fuse_iters), kwargs=dict(log=lambda m: print(m, flush=True)), daemon=True).start()
        else:
            print(f"fusion snapshots already in {a.evolve}", flush=True)
    if not glfw.init():
        sys.exit("glfw failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3); glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    if a.shot:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    win = glfw.create_window(W, H, os.path.basename(a.ply), None, None)
    if not win:
        sys.exit("no window")
    glfw.make_context_current(win); glfw.swap_interval(1)
    ctx = moderngl.create_context(); ctx.enable(moderngl.DEPTH_TEST); points = len(T) == 0
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG_PTS if points else FRAG)
    vbo_p = ctx.buffer(P.tobytes()); vbo_c = ctx.buffer(C.tobytes())
    if points:
        ctx.enable(moderngl.PROGRAM_POINT_SIZE); prog["psize"].value = a.point_size * 100.0
        vao = ctx.vertex_array(prog, [(vbo_p, "3f", "in_pos"), (vbo_c, "3f", "in_col")])
    else:
        ibo = ctx.buffer(T.tobytes()); vao = ctx.vertex_array(prog, [(vbo_p, "3f", "in_pos"), (vbo_c, "3f", "in_col")], ibo, index_element_size=4)
    print(f"on the GPU in {time.time() - t0:.1f}s", flush=True)
    state = dict(pos=np.array([0.0, 2.0, 0.0]), yaw=0.0, pitch=0.0, speed=3.0, lit=1, frame=0, drag=None, snaps=[], snap=-1, play=False, t_scan=0.0, t_play=0.0, by_poly=a.by_polygon)
    def poly_colours(labels):
        h = (labels.astype(np.uint32) * np.uint32(2654435761)) & np.uint32(0xFFFFFF)
        return (np.stack([(h >> 16) & 255, (h >> 8) & 255, h & 255], 1).astype(np.float32) / 255.0 * 0.75 + 0.2).astype(np.float32)
    def apply_colours():
        if state["by_poly"] and state["snaps"]:
            lf = state["snaps"][state["snap"]].replace("step_", "lab_")
            if os.path.exists(lf):
                try:
                    vbo_c.write(poly_colours(np.load(lf)).tobytes()); return
                except Exception:
                    pass
        vbo_c.write(C.tobytes())
    def scan_snaps():
        if not a.evolve:
            return
        import glob
        files = sorted(glob.glob(os.path.join(a.evolve, "step_*.npy")))
        if len(files) != len(state["snaps"]):
            was_last = state["snap"] == len(state["snaps"]) - 1; state["snaps"] = files
            if was_last or state["snap"] < 0:
                show_snap(len(files) - 1)
    def show_snap(k):
        if not state["snaps"]:
            return
        k = max(0, min(len(state["snaps"]) - 1, k))
        try:
            Xk = np.load(state["snaps"][k]).astype(np.float32)
        except Exception:
            return                                                   # still being written
        if len(Xk) == len(P):
            vbo_p.write(Xk.tobytes()); state["snap"] = k; apply_colours()
    if a.evolve:
        scan_snaps()
        if a.step >= 0:
            show_snap(a.step)
    def look_along(f):
        state["yaw"] = math.atan2(-f[0], -f[2]); state["pitch"] = math.asin(max(-1.0, min(1.0, f[1])))
    def go_frame(k):
        if cams is None:
            return
        k = max(0, min(len(cams["pos"]) - 1, k)); state["frame"] = k; state["pos"] = np.array(cams["pos"][k], float); look_along(cams["fwd"][k])
    go_frame(a.frame)
    if a.pose:
        e, n, hgt, hd, pt = (float(v) for v in a.pose.split(",")); state["pos"] = np.array([-e, hgt, n]); hd_r, pt_r = math.radians(hd), math.radians(pt)
        look_along([-math.sin(hd_r) * math.cos(pt_r), math.sin(pt_r), math.cos(hd_r) * math.cos(pt_r)])       # the files are mirrored in x: east = -x
    def on_key(w, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_R:
            go_frame(0)
        elif key == glfw.KEY_LEFT_BRACKET:
            go_frame(state["frame"] - 1)
        elif key == glfw.KEY_RIGHT_BRACKET:
            go_frame(state["frame"] + 1)
        elif key == glfw.KEY_L:
            state["lit"] = 1 - state["lit"]
        elif key == glfw.KEY_COMMA:
            state["play"] = False; show_snap(state["snap"] - 1)
        elif key == glfw.KEY_PERIOD:
            state["play"] = False; show_snap(state["snap"] + 1)
        elif key == glfw.KEY_HOME:
            state["play"] = False; show_snap(0)
        elif key == glfw.KEY_END:
            state["play"] = False; show_snap(len(state["snaps"]) - 1)
        elif key == glfw.KEY_P:
            state["play"] = not state["play"]
        elif key == glfw.KEY_C:
            state["by_poly"] = not state["by_poly"]; apply_colours()
    def on_button(w, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["drag"] = glfw.get_cursor_pos(w) if action == glfw.PRESS else None
    def on_move(w, x, y):
        if state["drag"] is not None:
            x0, y0 = state["drag"]; state["yaw"] -= (x - x0) * 0.0032; state["pitch"] = max(-1.5, min(1.5, state["pitch"] - (y - y0) * 0.0032)); state["drag"] = (x, y)
    def on_scroll(w, dx, dy):
        state["speed"] = max(0.2, min(60.0, state["speed"] * (1.15 ** dy)))
    glfw.set_key_callback(win, on_key); glfw.set_mouse_button_callback(win, on_button); glfw.set_cursor_pos_callback(win, on_move); glfw.set_scroll_callback(win, on_scroll)
    light = np.array([0.3, 1.0, 0.2]); light /= np.linalg.norm(light)
    if not points:
        prog["light"].value = tuple(float(v) for v in light)
    else:
        prog["psize"].value = a.point_size * 100.0
    last = time.time(); frames = 0; t_fps = last
    while not glfw.window_should_close(win):
        now = time.time(); dt = min(0.1, now - last); last = now
        fw, fh = glfw.get_framebuffer_size(win); ctx.viewport = (0, 0, fw, fh)
        if not a.shot:
            v = state["speed"] * (4.0 if (glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS) else 1.0) * dt
            cp = math.cos(state["pitch"]); yaw = state["yaw"]
            f = np.array([-math.sin(yaw) * cp, math.sin(state["pitch"]), -math.cos(yaw) * cp]); r = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
            if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS: state["pos"] = state["pos"] + f * v
            if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS: state["pos"] = state["pos"] - f * v
            if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS: state["pos"] = state["pos"] + r * v
            if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS: state["pos"] = state["pos"] - r * v
            if glfw.get_key(win, glfw.KEY_E) == glfw.PRESS: state["pos"][1] += v
            if glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS: state["pos"][1] -= v
        if a.evolve and now - state["t_scan"] > 2.0:
            state["t_scan"] = now; scan_snaps()
        if state["play"] and now - state["t_play"] > 0.25:
            state["t_play"] = now; show_snap(state["snap"] + 1 if state["snap"] + 1 < len(state["snaps"]) else 0)
        mvp = perspective(103.0, fw / max(1, fh), 0.05, 600.0) @ view_matrix(state["pos"], state["yaw"], state["pitch"])
        prog["mvp"].write(mvp.T.astype(np.float32).tobytes())
        if not points:
            prog["lit"].value = state["lit"]
        ctx.clear(0.06, 0.08, 0.1); vao.render(moderngl.POINTS if points else moderngl.TRIANGLES)
        if a.shot:
            from PIL import Image
            img = Image.frombytes("RGB", (fw, fh), ctx.screen.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM); img.save(a.shot, quality=92); print("->", a.shot); break
        glfw.swap_buffers(win); glfw.poll_events(); frames += 1
        if now - t_fps > 0.5:
            p = state["pos"]; glfw.set_window_title(win, f"{os.path.basename(a.ply)}  east {-p[0]:.1f}  up {p[1]:.1f}  north {p[2]:.1f}  heading {((180 - math.degrees(state['yaw'])) % 360):.0f}  frame {state['frame']}  speed {state['speed']:.1f} m/s  {frames / (now - t_fps):.0f} fps" + (f"   step {os.path.basename(state['snaps'][state['snap']])[5:9]} ({state['snap'] + 1}/{len(state['snaps'])}){' playing' if state['play'] else ''}" if state["snaps"] else "")); frames = 0; t_fps = now
    glfw.terminate()


if __name__ == "__main__":
    main()
