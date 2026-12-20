#!/usr/bin/env python
"""Walk simulator: renders first-person frames of the merged map along a path and
writes them in the cartographer's capture layout, so the SLAM replays them unchanged.

Two ways to give the path
  --script walk.json   a key/mouse script (list of segments, see below).  The walk is
                       simulated at 125 Hz exactly like the SLAM's key-log model:
                       5.5 m/s while W/A/S/D are held, yaw += k * dx, pitch -= k * dy with
                       k = 0.00023271056693257726 rad/px.  Produces frames + poses.json +
                       an input log (input.jsonl) in the input logger's format.
  --poses poses.json   explicit camera poses [{"t": s, "x":, "y":, "z":, "yaw":, "pitch":}, ...]
                       (metres / radians, pose frame below); frames + poses.json only.

Floor following (--floor-mode): "controller" (default) samples a 0.3 m disk, takes the
median surface height and only accepts a new level once it has persisted for 0.4 m of
travel (stairs register, 25 cm detail does not); "simple" is the old centre sample.

Pose frame (poses.json and scripts): x east, y up, z north; yaw = right turn, positive,
measured from north (+z); pitch up positive.  Heading at yaw psi is (sin psi, 0, cos psi).
Relation to the map export's frame (right-handed, Y up): x_pose = x_map, y_pose = y_map,
z_pose = -z_map.  Positions are the EYE, i.e. floor + eye height.

Script segments (durations in seconds):
  {"t": 4.0, "keys": "W"}                       hold W for 4 s
  {"t": 2.0, "keys": "W", "turn_deg": 90}       hold W and turn right 90 deg smoothly
  {"t": 1.0, "keys": "", "turn_deg": -45, "pitch_deg": -10}   stand, turn left, look down to -10 deg (absolute target)
  {"t": 3.0, "keys": "WD"}                      W + D (diagonal, still 5.5 m/s)
Top-level script keys: "start": [x, z], "yaw_deg": 0, "pitch_deg": 0, "eye": 1.32, "segments": [...]

Output layout (<out>/)
  stream/sNNNNNN.jpg, stream/stream.jsonl   {"i": N, "t_wall_ns": ns, "file": "sNNNNNN.jpg"}
  input.jsonl                                mouse_move / key lines (script mode)
  poses.json                                 ground truth per frame
  contact_sheet.png                          every 20th frame

Example
  python walk_render.py --scene /mnt/d/ow_assets/kingsrow/kingsrow.npz --script demo_walk.json \
      --out /mnt/d/ow_assets/renders/demo --fps 6
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MOUSE_RAD_PER_PX = 0.00023271056693257726
WALK_SPEED = 5.5
INPUT_HZ = 125
VK = {"W": (87, 17), "A": (65, 30), "S": (83, 31), "D": (68, 32), "F9": (120, 67), "F10": (121, 68)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- floor
class FloorQuery:
    """Highest upward-facing surface under a point, from the merged triangles."""

    def __init__(self, V, F, N_face=None, cell=0.5, min_up=0.6):
        tri = V[F.astype(np.int64)]                       # (M,3,3)
        if N_face is None:
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            ln = np.linalg.norm(n, axis=1)
            ln[ln == 0] = 1
            n = n / ln[:, None]
        else:
            n = N_face
        # floors may be wound either way in the export (mirrored instances, CW meshes):
        # keep every near-horizontal triangle and make its normal point up
        up = np.abs(n[:, 1]) > min_up
        self.tri = tri[up]
        self.n = n[up] * np.sign(n[up][:, 1:2])
        self.cell = cell
        lo = self.tri[:, :, [0, 2]].min(1)
        hi = self.tri[:, :, [0, 2]].max(1)
        self.origin = lo.min(0) - cell
        shape = np.ceil((hi.max(0) - self.origin) / cell).astype(int) + 2
        self.shape = shape
        # bucket triangles into the cells of their xz bounding box
        c0 = np.floor((lo - self.origin) / cell).astype(int)
        c1 = np.floor((hi - self.origin) / cell).astype(int)
        span = (c1 - c0 + 1)
        big = span.prod(1) > 400                            # huge floor slabs: bucket coarsely later
        idx_cells, idx_tris = [], []
        for i in np.nonzero(~big)[0]:
            xs = np.arange(c0[i, 0], c1[i, 0] + 1)
            zs = np.arange(c0[i, 1], c1[i, 1] + 1)
            cc = (xs[:, None] * shape[1] + zs[None, :]).ravel()
            idx_cells.append(cc)
            idx_tris.append(np.full(len(cc), i))
        self.big = np.nonzero(big)[0]
        cells = np.concatenate(idx_cells) if idx_cells else np.zeros(0, int)
        tris = np.concatenate(idx_tris) if idx_tris else np.zeros(0, int)
        order = np.argsort(cells, kind="stable")
        self.cells_sorted = cells[order]
        self.tris_sorted = tris[order]

    def _candidates(self, x, z):
        cx = int(math.floor((x - self.origin[0]) / self.cell))
        cz = int(math.floor((z - self.origin[1]) / self.cell))
        if cx < 0 or cz < 0 or cx >= self.shape[0] or cz >= self.shape[1]:
            return self.big
        c = cx * self.shape[1] + cz
        a = np.searchsorted(self.cells_sorted, c, "left")
        b = np.searchsorted(self.cells_sorted, c, "right")
        return np.concatenate([self.tris_sorted[a:b], self.big])

    def heights(self, x, z):
        """all floor heights under (x,z) (map frame), descending"""
        cand = self._candidates(x, z)
        if len(cand) == 0:
            return np.zeros(0)
        t = self.tri[cand]
        # 2D point in triangle (xz)
        ax, az = t[:, 0, 0], t[:, 0, 2]
        bx, bz = t[:, 1, 0], t[:, 1, 2]
        cx, cz = t[:, 2, 0], t[:, 2, 2]
        d1 = (x - bx) * (az - bz) - (ax - bx) * (z - bz)
        d2 = (x - cx) * (bz - cz) - (bx - cx) * (z - cz)
        d3 = (x - ax) * (cz - az) - (cx - ax) * (z - az)
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        inside = ~(neg & pos)
        if not inside.any():
            return np.zeros(0)
        t = t[inside]
        n = self.n[cand][inside]
        # plane: n . (p - a) = 0 -> y
        a = t[:, 0]
        ny = n[:, 1]
        ny[np.abs(ny) < 1e-6] = 1e-6
        y = a[:, 1] - (n[:, 0] * (x - a[:, 0]) + n[:, 2] * (z - a[:, 2])) / ny
        return np.sort(y)[::-1]

    def floor_at(self, x, z, y_ref, step_up=0.6, drop=3.0, search=0.35):
        """highest floor within [y_ref-drop, y_ref+step_up] under (x,z); if the exact point has
        none (a crack, a prop), the 8 points `search` metres around it are tried too."""
        offs = [(0, 0)] if search <= 0 else [(0, 0), (search, 0), (-search, 0), (0, search), (0, -search),
                                              (search, search), (-search, -search), (search, -search), (-search, search)]
        for dx, dz in offs:
            hs = self.heights(x + dx, z + dz)
            ok = hs[(hs <= y_ref + step_up) & (hs >= y_ref - drop)]
            if len(ok):
                return float(ok[0])
        return None


class FloorController:
    """Character-controller style floor following.

    Each tick the floor is sampled on a disk (radius `radius`, `n_samples` points plus the
    centre); for every sample the highest surface within [level - drop, level + step_up] is
    taken and the per-tick candidate is the median of the samples.  The level only changes
    when the candidate has been on the same side of the current level, by more than
    `deadband`, for `persist` metres of travel - and then the level jumps to the latest
    candidate.  A flight of 0.17 m steps every 0.28 m therefore registers as a climb (the
    median rises steadily and is accepted every `persist_small` metres, then the level glides
    to it at `glide` m per m), while periodic 25 cm detail (ribs, cobbles, a 0.6 m hole)
    changes side before `persist_small` metres and is ignored.  Changes >= `small` metres
    (a landing, a platform edge) are accepted after `persist` metres.  mode="simple" reproduces the
    old behaviour (centre sample, +-step per tick, no persistence).
    """

    def __init__(self, floor, level, mode="controller", radius=0.3, n_samples=8, step_up=0.6, drop=1.0,
                 deadband=0.08, persist=0.4, persist_small=1.0, small=0.3, glide=1.5):
        self.floor = floor
        self.level = float(level)
        self.target = float(level)
        self.mode = mode
        self.radius = radius
        self.step_up = step_up
        self.drop = drop
        self.deadband = deadband
        self.persist = persist              # metres of travel before a change >= `small` is accepted
        self.persist_small = persist_small  # ... before a change smaller than `small` is accepted
        self.small = small
        self.glide = glide                  # max level change per metre of travel once accepted
        self.offsets = [(0.0, 0.0)] + [(radius * math.cos(2 * math.pi * k / n_samples), radius * math.sin(2 * math.pi * k / n_samples))
                                       for k in range(n_samples)]
        self._pending_sign = 0
        self._pending_dist = 0.0
        self._pending_value = None

    def candidate(self, xm, zm):
        hs = []
        for dx, dz in self.offsets:
            h = self.floor.floor_at(xm + dx, zm + dz, self.level, step_up=self.step_up, drop=self.drop, search=0.0)
            if h is not None:
                hs.append(h)
        if len(hs) < max(3, len(self.offsets) // 3):
            return None
        return float(np.median(hs))

    def update(self, xm, zm, travelled):
        """xm, zm: map-frame position; travelled: metres moved since the last call."""
        if self.mode == "simple":
            f = self.floor.floor_at(xm, zm, self.level, step_up=0.35, drop=0.35)
            if f is not None:
                self.level = f
            return self.level
        c = self.candidate(xm, zm)
        if c is not None:
            diff = c - self.target
            if abs(diff) <= self.deadband:
                self._pending_sign = 0
                self._pending_dist = 0.0
            else:
                sign = 1 if diff > 0 else -1
                if sign != self._pending_sign:
                    self._pending_sign = sign
                    self._pending_dist = 0.0
                self._pending_dist += travelled
                need = self.persist if abs(diff) >= self.small else self.persist_small
                if self._pending_dist >= need:
                    self.target = c
                    self._pending_sign = 0
                    self._pending_dist = 0.0
        # glide towards the accepted target (a staircase becomes a steady climb)
        lim = self.glide * travelled
        d = self.target - self.level
        self.level += max(-lim, min(lim, d))
        return self.level


# ----------------------------------------------------------------------------- walk simulation
def simulate_script(script, floor=None, units_per_m=1.0, map_from_pose=None, floor_mode="controller"):
    """Return (ticks, events). ticks: list of (t, x, y, z, yaw, pitch) at 125 Hz in the pose frame
    (metres, eye position).  events: input-log events [(t, kind, payload)]."""
    k = MOUSE_RAD_PER_PX
    dt = 1.0 / INPUT_HZ
    x, z = [float(v) for v in script.get("start", [0.0, 0.0])]
    yaw = math.radians(float(script.get("yaw_deg", 0.0)))
    pitch = math.radians(float(script.get("pitch_deg", 0.0)))
    eye = float(script.get("eye", 1.32))
    y_floor = float(script.get("start_y", 0.5))
    if floor is not None:
        found = None
        for r in (0.0, 0.5, 1.0, 1.5):
            for dx, dz in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
                hs = floor.heights(map_from_pose(x, z)[0] + dx, map_from_pose(x, z)[1] + dz)
                hs = hs[np.abs(hs - y_floor) < 2.5]
                if len(hs):
                    found = float(hs[np.argmin(np.abs(hs - y_floor))])
                    break
            if found is not None:
                break
        if found is None:
            log("WARNING: no floor within 2.5 m of start_y=%.2f at the start; using start_y" % y_floor)
        else:
            y_floor = found
    ctrl = FloorController(floor, y_floor, mode=floor_mode) if floor is not None else None
    ticks = []
    events = []
    t = 0.0
    held = set()
    dx_rem = 0.0
    dy_rem = 0.0
    for seg in script["segments"]:
        dur = float(seg["t"])
        n = max(1, int(round(dur * INPUT_HZ)))
        keys = set(seg.get("keys", "").upper())
        turn = math.radians(float(seg.get("turn_deg", 0.0)))
        pitch_target = seg.get("pitch_deg", None)
        dpitch_total = (math.radians(float(pitch_target)) - pitch) if pitch_target is not None else 0.0
        # key transitions
        for kname in sorted(held - keys):
            events.append((t, "key", ("up", kname)))
        for kname in sorted(keys - held):
            events.append((t, "key", ("down", kname)))
        held = keys
        for i in range(n):
            # smooth (raised-cosine) turn profile over the segment
            w = (1 - math.cos(math.pi * (i + 1) / n)) / 2 - (1 - math.cos(math.pi * i / n)) / 2
            want_dx = (turn * w) / k + dx_rem
            dx = int(round(want_dx))
            dx_rem = want_dx - dx
            want_dy = (-dpitch_total * w) / k + dy_rem
            dy = int(round(want_dy))
            dy_rem = want_dy - dy
            if dx or dy:
                events.append((t, "mouse", (dx, dy)))
            yaw += k * dx
            pitch -= k * dy
            pitch = max(-math.pi / 2 + 0.01, min(math.pi / 2 - 0.01, pitch))
            # movement
            fwd = (1 if "W" in held else 0) - (1 if "S" in held else 0)
            side = (1 if "D" in held else 0) - (1 if "A" in held else 0)
            if fwd or side:
                L = math.hypot(fwd, side)
                vx = (fwd * math.sin(yaw) + side * math.cos(yaw)) / L * WALK_SPEED
                vz = (fwd * math.cos(yaw) - side * math.sin(yaw)) / L * WALK_SPEED
                x += vx * dt
                z += vz * dt
                if ctrl is not None:
                    y_floor = ctrl.update(*map_from_pose(x, z), travelled=math.hypot(vx, vz) * dt)
            t += dt
            ticks.append((t, x, y_floor + eye, z, yaw, pitch))
    for kname in sorted(held):
        events.append((t, "key", ("up", kname)))
    return ticks, events


def sample_poses(ticks, fps, duration=None):
    T = np.array([tk[0] for tk in ticks])
    P = np.array([tk[1:] for tk in ticks])
    t_end = duration if duration else T[-1]
    times = np.arange(0.0, t_end + 1e-9, 1.0 / fps)
    out = []
    for tt in times:
        i = min(len(T) - 1, int(np.searchsorted(T, tt)))
        out.append({"t": float(tt), "x": float(P[i, 0]), "y": float(P[i, 1]), "z": float(P[i, 2]),
                    "yaw": float(P[i, 3]), "pitch": float(P[i, 4])})
    return out


# ----------------------------------------------------------------------------- renderer
VERT = """
#version 330
uniform mat4 u_vp;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in float in_layer; in float in_alpha;
out vec3 v_nrm; out vec2 v_uv; flat out float v_layer; flat out float v_alpha; out vec3 v_pos;
void main(){ gl_Position = u_vp * vec4(in_pos,1.0); v_nrm=in_nrm; v_uv=in_uv; v_layer=in_layer; v_alpha=in_alpha; v_pos=in_pos; }
"""
FRAG = """
#version 330
uniform sampler2DArray u_tex;
uniform vec3 u_sun; uniform float u_ambient; uniform float u_sunk; uniform vec3 u_cam; uniform float u_fog;
in vec3 v_nrm; in vec2 v_uv; flat in float v_layer; flat in float v_alpha; in vec3 v_pos;
out vec4 f_color;
void main(){
  vec4 c = texture(u_tex, vec3(v_uv, v_layer));
  if (v_alpha > 0.5 && c.a < 0.5) discard;
  vec3 n = normalize(v_nrm);
  if (!gl_FrontFacing) n = -n;
  float ndl = max(dot(n, u_sun), 0.0);
  float hemi = 0.5 + 0.5 * n.y;
  float light = u_ambient * (0.6 + 0.4 * hemi) + u_sunk * ndl;
  vec3 col = c.rgb * light;
  float d = length(v_pos - u_cam);
  float fog = 1.0 - exp(-d * u_fog);
  col = mix(col, vec3(0.45, 0.5, 0.6), fog);
  f_color = vec4(col, 1.0);
}
"""


def perspective(hfov_deg, aspect, near, far):
    hf = math.radians(hfov_deg)
    f_x = 1.0 / math.tan(hf / 2)          # x focal (NDC)
    f_y = f_x * aspect                      # y focal = f_x * (w/h)
    M = np.zeros((4, 4), np.float32)
    M[0, 0] = f_x
    M[1, 1] = f_y
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = 2 * far * near / (near - far)
    M[3, 2] = -1.0
    return M


def look_at(eye, fwd, up=(0, 1, 0)):
    f = np.asarray(fwd, np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3] = r
    M[1, :3] = u
    M[2, :3] = -f
    M[:3, 3] = -M[:3, :3] @ np.asarray(eye, np.float64)
    return M.astype(np.float32)


class Renderer:
    def __init__(self, npz_path, width=1280, height=720, hfov=103.0, tex_size=512, units_per_m=1.0,
                 ambient=0.75, sun=0.5, sun_dir=(0.3, 1.0, 0.2), fog=0.004, msaa=4):
        import moderngl
        self.w, self.h, self.hfov = width, height, hfov
        self.units = units_per_m
        self.ambient, self.sunk, self.fog = ambient, sun, fog
        self.sun_dir = np.asarray(sun_dir, np.float32) / np.linalg.norm(sun_dir)
        log("loading scene", npz_path)
        d = np.load(npz_path, allow_pickle=False)
        V = d["vertices"].astype(np.float32) / units_per_m
        N = d["normals"].astype(np.float32)
        UV = d["uv"].astype(np.float32)
        F = d["faces"].astype(np.uint32)
        FM = d["face_material"].astype(np.int64)
        alb = [str(s) for s in d["material_albedo"]]
        alpha = d["material_alpha"].astype(bool)
        self.V, self.F = V, F
        nmat = len(alb)
        # per-vertex material (vertices are not shared between meshes)
        VM = np.zeros(len(V), np.int64)
        VM[F[:, 0]] = FM
        VM[F[:, 1]] = FM
        VM[F[:, 2]] = FM
        self.ctx = moderngl.create_standalone_context(backend="egl")
        ctx = self.ctx
        log("GL:", ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"])
        max_layers = int(ctx.info.get("GL_MAX_ARRAY_TEXTURE_LAYERS", 256))
        self.layers_per_array = max(1, min(max_layers, 1024))
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        # textures
        tex = self._load_textures(npz_path, alb, tex_size)
        self.tex_arrays = []
        for start in range(0, nmat, self.layers_per_array):
            chunk = tex[start:start + self.layers_per_array]
            ta = ctx.texture_array((tex_size, tex_size, len(chunk)), 4, chunk.tobytes())
            ta.build_mipmaps()
            ta.anisotropy = 8.0
            ta.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            ta.repeat_x = ta.repeat_y = True
            self.tex_arrays.append(ta)
        del tex
        # geometry
        layer = (VM % self.layers_per_array).astype(np.float32)
        aflag = alpha[VM].astype(np.float32)
        vb = np.column_stack([V, N, UV, layer, aflag]).astype(np.float32)
        self.vbo = ctx.buffer(vb.tobytes())
        del vb
        self.vaos = []
        chunk_of_face = FM // self.layers_per_array
        for ci in range(len(self.tex_arrays)):
            sel = F[chunk_of_face == ci]
            if len(sel) == 0:
                self.vaos.append(None)
                continue
            ibo = ctx.buffer(sel.astype(np.uint32).tobytes())
            vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 2f 1f 1f", "in_pos", "in_nrm", "in_uv", "in_layer", "in_alpha")],
                                   index_buffer=ibo, index_element_size=4)
            self.vaos.append(vao)
        self.msaa = msaa
        self.proj = perspective(hfov, width / height, 0.05, 3000.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        log("renderer ready: %d verts, %d tris, %d materials in %d texture arrays" % (len(V), len(F), nmat, len(self.tex_arrays)))

    def _load_textures(self, npz_path, alb, size):
        cache = os.path.splitext(npz_path)[0] + "_tex%d.npy" % size
        if os.path.exists(cache):
            arr = np.load(cache)
            if arr.shape[0] == len(alb):
                log("textures from cache", cache)
                return arr
        from PIL import Image
        arr = np.zeros((len(alb), size, size, 4), np.uint8)
        arr[..., :3] = 150
        arr[..., 3] = 255
        t0 = time.time()
        for i, p in enumerate(alb):
            if not p or not os.path.exists(p):
                continue
            try:
                im = Image.open(p).convert("RGBA").resize((size, size), Image.LANCZOS)
                arr[i] = np.asarray(im)
            except Exception as e:  # noqa
                log("texture failed", p, e)
            if i % 200 == 0:
                log("textures %d/%d (%.0fs)" % (i, len(alb), time.time() - t0))
        np.save(cache, arr)
        return arr

    def _target(self, size):
        """framebuffers for a given size (cached)"""
        if not hasattr(self, "_fbos"):
            self._fbos = {}
        if size not in self._fbos:
            w, h = size
            ms = None
            if self.msaa > 1:
                ms = self.ctx.framebuffer(color_attachments=[self.ctx.renderbuffer((w, h), 4, samples=self.msaa)],
                                          depth_attachment=self.ctx.depth_renderbuffer((w, h), samples=self.msaa))
            fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((w, h), 4)],
                                       depth_attachment=self.ctx.depth_texture((w, h)))
            self._fbos[size] = (ms, fbo)
        return self._fbos[size]

    def render(self, eye_map, fwd_map, up=(0, 1, 0), proj=None, size=None, want_depth=False):
        import moderngl
        size = size or (self.w, self.h)
        proj = self.proj if proj is None else proj
        view = look_at(eye_map, fwd_map, up)
        vp = (proj @ view).T.copy()      # column-major for GL
        self.prog["u_vp"].write(vp.astype(np.float32).tobytes())
        self.prog["u_sun"].value = tuple(float(v) for v in self.sun_dir)
        self.prog["u_ambient"].value = self.ambient
        self.prog["u_sunk"].value = self.sunk
        self.prog["u_fog"].value = self.fog
        self.prog["u_cam"].value = tuple(float(v) for v in eye_map)
        ms, fbo = self._target(size)
        target = ms if ms is not None else fbo
        target.use()
        self.ctx.clear(0.45, 0.5, 0.6, 1.0)
        for ta, vao in zip(self.tex_arrays, self.vaos):
            if vao is None:
                continue
            ta.use(0)
            self.prog["u_tex"].value = 0
            vao.render(moderngl.TRIANGLES)
        if ms is not None:
            self.ctx.copy_framebuffer(fbo, ms)
        data = fbo.read(components=3)
        img = np.frombuffer(data, np.uint8).reshape(size[1], size[0], 3)[::-1]
        if want_depth:
            d = np.frombuffer(fbo.read(attachment=-1, dtype="f4", components=1), np.float32).reshape(size[1], size[0])[::-1]
            return img, d
        return img


def pose_to_map(x, y, z):
    return (x, y, -z)


def fwd_map(yaw, pitch):
    return (math.cos(pitch) * math.sin(yaw), math.sin(pitch), -math.cos(pitch) * math.cos(yaw))


def write_input_log(path, events, t0_ns):
    """Input logger format; only the fields the SLAM's regexes need, in their order."""
    with open(path, "w") as f:
        f.write(json.dumps({"type": "header", "version": 1, "qpc_freq_hz": 10000000,
                            "started_qpc_ns": 0, "started_wall_ns": t0_ns, "pid": 0, "synthetic": "owsim"}) + "\n")
        for t, kind, payload in events:
            t_ns = t0_ns + int(round(t * 1e9))
            if kind == "mouse":
                dx, dy = payload
                f.write('{"t_qpc_ns":%d,"t_wall_ns":%d,"type":"mouse_move","dx":%d,"dy":%d,"absolute":false}\n' % (t_ns - t0_ns, t_ns, dx, dy))
            else:
                ev, name = payload
                vk, scan = VK.get(name, (0, 0))
                f.write('{"t_qpc_ns":%d,"t_wall_ns":%d,"type":"key","event":"%s","vk":%d,"name":"%s","scan":%d,"extended":false,"repeat":false}\n'
                        % (t_ns - t0_ns, t_ns, ev, vk, name, scan))


def contact_sheet(frames_dir, poses, out_path, every=20, cols=4, thumb=(320, 180)):
    import cv2
    picks = [p for i, p in enumerate(poses) if i % every == 0]
    if not picks:
        return
    rows = (len(picks) + cols - 1) // cols
    sheet = np.full((rows * (thumb[1] + 18), cols * thumb[0], 3), 30, np.uint8)
    for k, p in enumerate(picks):
        im = cv2.imread(os.path.join(frames_dir, p["file"]))
        if im is None:
            continue
        im = cv2.resize(im, thumb)
        r, c = divmod(k, cols)
        y0 = r * (thumb[1] + 18)
        sheet[y0:y0 + thumb[1], c * thumb[0]:(c + 1) * thumb[0]] = im
        label = "#%d t=%.1fs x=%.1f z=%.1f yaw=%.0f" % (p["i"], p["t"], p["x"], p["z"], math.degrees(p["yaw"]))
        cv2.putText(sheet, label, (c * thumb[0] + 4, y0 + thumb[1] + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, sheet)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="merged scene npz from scene.py")
    ap.add_argument("--script", help="walk script json (key/mouse driven)")
    ap.add_argument("--poses", help="explicit poses json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--hfov", type=float, default=103.0)
    ap.add_argument("--eye", type=float, default=None, help="eye height above the floor (m); overrides the script")
    ap.add_argument("--units-per-m", type=float, default=1.0, help="export units per metre (scene.py / REPORT.md)")
    ap.add_argument("--tex-size", type=int, default=512)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--ambient", type=float, default=0.75)
    ap.add_argument("--sun", type=float, default=0.5)
    ap.add_argument("--fog", type=float, default=0.004)
    ap.add_argument("--msaa", type=int, default=4)
    ap.add_argument("--t0-ns", type=int, default=None, help="wall-clock origin (ns) of the synthetic capture")
    ap.add_argument("--no-floor", action="store_true", help="do not follow the floor height (use start_y)")
    ap.add_argument("--floor-mode", default="controller", choices=["controller", "simple"],
                    help="controller: disk-sampled median with persistence (default); simple: old centre-sample +-0.35 m per tick")
    ap.add_argument("--floor-npz", default=None, help="follow the floor of this mesh (e.g. the collision geometry) instead of the rendered one")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    if not args.script and not args.poses:
        ap.error("give --script or --poses")
    os.makedirs(os.path.join(args.out, "stream"), exist_ok=True)
    t0_ns = args.t0_ns if args.t0_ns is not None else int(time.time() * 1e9)

    R = Renderer(args.scene, args.width, args.height, args.hfov, args.tex_size, args.units_per_m,
                 ambient=args.ambient, sun=args.sun, fog=args.fog, msaa=args.msaa)
    map_from_pose = lambda x, z: (x, -z)  # noqa: E731  (xz only)

    events = []
    if args.script:
        with open(args.script) as f:
            script = json.load(f)
        if args.eye is not None:
            script["eye"] = args.eye
        floor = None
        if not args.no_floor:
            log("building floor index")
            if args.floor_npz:
                fz = np.load(args.floor_npz, allow_pickle=False); floor = FloorQuery(fz["vertices"], fz["faces"])
                log(f"floor from {args.floor_npz}: {len(fz['faces'])} triangles")
            else:
                floor = FloorQuery(R.V, R.F)
        ticks, events = simulate_script(script, floor=floor, map_from_pose=map_from_pose, floor_mode=args.floor_mode)
        poses = sample_poses(ticks, args.fps)
        log("script: %d ticks, %.1f s, %d input events, %d frames" % (len(ticks), ticks[-1][0], len(events), len(poses)))
    else:
        with open(args.poses) as f:
            poses = json.load(f)
        if isinstance(poses, dict):
            poses = poses["poses"]
    if args.max_frames:
        poses = poses[:args.max_frames]

    import cv2
    stream_dir = os.path.join(args.out, "stream")
    idx = open(os.path.join(stream_dir, "stream.jsonl"), "w")
    gt = []
    t_start = time.time()
    for i, p in enumerate(poses):
        eye = pose_to_map(p["x"], p["y"], p["z"])
        img = R.render(eye, fwd_map(p["yaw"], p["pitch"]))
        name = "s%06d.jpg" % i
        cv2.imwrite(os.path.join(stream_dir, name), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        t_ns = t0_ns + int(round(p["t"] * 1e9))
        idx.write(json.dumps({"i": i, "t_wall_ns": t_ns, "file": name}) + "\n")
        gt.append({"i": i, "t_ns": t_ns, "t": p["t"], "x": p["x"], "y": p["y"], "z": p["z"], "yaw": p["yaw"], "pitch": p["pitch"], "file": name})
        if i % 50 == 0:
            log("frame %d/%d (%.1f fps)" % (i, len(poses), (i + 1) / max(1e-6, time.time() - t_start)))
    idx.close()
    with open(os.path.join(args.out, "poses.json"), "w") as f:
        json.dump({"frame": "x east, y up, z north; yaw right-positive from north; pitch up positive; "
                            "x_pose=x_map, y_pose=y_map, z_pose=-z_map; position is the eye",
                   "eye_height_m": (script.get("eye", 1.32) if args.script else None),
                   "hfov_deg": args.hfov, "width": args.width, "height": args.height, "fps": args.fps,
                   "mouse_rad_per_px": MOUSE_RAD_PER_PX, "walk_speed_mps": WALK_SPEED, "t0_ns": t0_ns,
                   "poses": gt}, f, indent=1)
    if events:
        write_input_log(os.path.join(args.out, "input.jsonl"), events, t0_ns)
    contact_sheet(stream_dir, gt, os.path.join(args.out, "contact_sheet.png"))
    log("done: %d frames -> %s" % (len(gt), args.out))


if __name__ == "__main__":
    main()
