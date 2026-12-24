#!/usr/bin/env python3
"""A CT scan of the map: a top-down view of only what lies within a thin horizontal slab, the altitude on the wheel.

Takes the owned-points world (splat_mesh --raw-points), any mesh .ply (its vertices) or a splat export
(splat_export / binarised_*.ply: Gaussian centres, colours from the SH constant term, sizes from the scales).
Everything goes to the GPU once; the slab is a shader test, so scrolling is instant whatever the size.

Two views, Tab switches.  Plan: the slab seen from above.  Height map: an isometric terrain of the highest
surface below the view plane, probed per cell (--radius 0, a point check) or as the maximum within a cylinder of
--radius around each cell; the view plane hangs above it as a faint sheet.

Controls: wheel moves the altitude (shift: 5x) · drag pans (plan) or turns (height map; W A S D pan there) · + and -
zoom (or ctrl + wheel) · [ and ] thin and thicken the slab (plan) or shrink and widen the cylinder (height map) ·
C colours the terrain by the points instead of by height · F toggles --fill (a hole takes the nearest surface within
the fill radius, the point check widened until it hits) · G toggles headroom (by default a surface is ground only
with the traveller's height of free air above it, so sills, signs and lintels below the plane are walked under) ·
P plays the altitude upward · R resets · Esc quits.
Paths: right click places the start on the surface under the cursor, shift + right click the end, and a shortest
path is drawn when one exists.  Navigation runs on a fixed model of the ground built once from the whole cloud,
every layer with the traveller's headroom (a street under a bridge and the bridge are both there); the view plane
only decides which surface a click lands on.  The traveller is a point 1.3 m above the ground directly below it, moving
between neighbouring cells; a step is allowed when the straight line between its two positions crosses no occupied
voxel of the point cloud (--voxel) and climbs no more than --max-climb.  --start / --end east,north place them from
the command line.
East is right, north is up (the files are mirrored for the fly viewers; this undoes it).  --shot renders one frame.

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
    ap.add_argument("--iso", action="store_true", help="start in the height-map view"); ap.add_argument("--radius", type=float, default=0.0, help="cylinder radius of the height probe (m); 0 = point check")
    ap.add_argument("--cell", type=float, default=0.25, help="height-map cell (m)"); ap.add_argument("--centre", default=None, help="east,north to start on")
    ap.add_argument("--by-colour", action="store_true", help="height map coloured by the points rather than by height")
    ap.add_argument("--fill", type=float, default=0.0, help="fill holes in the height map: an empty cell takes the nearest cell with a surface, searching outward up to this radius (m); 0 = off; F toggles")
    ap.add_argument("--agent-h", type=float, default=1.3, help="the traveller's height above the ground under it (m)"); ap.add_argument("--max-climb", type=float, default=0.22, help="largest rise of the ground a step to the next cell may take (m): a stair tread rises 0.17-0.20, a wall-face ladder exactly one voxel, 0.25, because a wall fills its voxels to the top")
    ap.add_argument("--voxel", type=float, default=0.25, help="occupancy voxel for the free-space test (m)"); ap.add_argument("--start", default=None, help="east,north[,height]"); ap.add_argument("--end", default=None, help="east,north[,height]")
    ap.add_argument("--max-drop", type=float, default=3.0, help="largest fall of the ground between neighbouring cells a step may take (m)")
    ap.add_argument("--ground-clear", type=float, default=0.75, help="a voxel is ground only with this much free air directly above it (m); rejects the faces of walls, which the traveller would otherwise climb like a ladder, and clears door arches")
    ap.add_argument("--solid", type=int, default=12, help="a voxel blocks the traveller's line only with at least this many points in it (a stray point at head height is not a wall)")
    ap.add_argument("--ground-solid", type=int, default=3, help="a voxel can be ground with this many points (a sparse stair tread is still a tread)")
    ap.add_argument("--support", type=int, default=0, help="optional: a ground voxel must have ground within one voxel of its height in at least this many of its 8 neighbouring columns (0: off)")
    ap.add_argument("--max-slope", type=float, default=90.0, help="optional: a voxel is ground only if the plane through its 75 cm block of points faces up within this many degrees of vertical (90: off; at 45 it keeps 82% of a crumpled floor and 19% of a wall, too blunt to be the default)")
    ap.add_argument("--stride", type=int, default=2, help="steps may also reach cells two away (bridging a missing tread), with the climb limit scaled by the distance")
    ap.add_argument("--batch", type=int, default=0, help="test: plan this many random street-level routes and report how far each rises above its ends")
    ap.add_argument("--headroom", action="store_true", help="view only: show as terrain just the surfaces with the traveller's height of free air above them (G toggles); navigation is unaffected")
    ap.add_argument("--click", default=None, help="test: perform a right click at these window pixels (x,y) before the shot")
    ap.add_argument("--dump-path", default=None, help="test: save the planned path (east, ground height, north per step) to this .npy")
    ap.add_argument("--dump-reach", default=None, help="test: save every ground voxel (east, height, north, reachable-from-start flag) to this .npy")
    ap.add_argument("--bench", action="store_true", help="test: time 60 frames while panning in each view and exit")
    a = ap.parse_args()
    import glfw, moderngl
    W, H = (int(v) for v in a.size.split("x")); t0 = time.time()
    P, C, S = read_any_ply(a.ply); n = len(P); print(f"{n:,} points read in {time.time() - t0:.1f}s; y {P[:, 1].min():.1f}..{P[:, 1].max():.1f} m", flush=True)
    east = -P[:, 0]; north = P[:, 2]; c0 = np.array([np.median(east), np.median(north)], np.float32)
    if a.centre:
        c0 = np.array([float(v) for v in a.centre.split(",")], np.float32)
    if not glfw.init():
        sys.exit("glfw failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3); glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    if a.shot:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    win = glfw.create_window(W, H, "slice", None, None); glfw.make_context_current(win); glfw.swap_interval(1)
    ctx = moderngl.create_context(); ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    vao = ctx.vertex_array(prog, [(ctx.buffer(P.tobytes()), "3f", "in_pos"), (ctx.buffer(C.tobytes()), "3f", "in_col"), (ctx.buffer(S.tobytes()), "1f", "in_size")])
    st = dict(alt=a.alt, thick=a.thick, ppm=a.ppm, centre=c0.copy(), drag=None, play=False, iso=a.iso, radius=a.radius, yaw=math.radians(45), elev=math.radians(35), by_colour=a.by_colour, dirty=True, t_hm=0.0, fill=a.fill > 0)
    # ---- the height map: points rendered top-down into a small buffer, the highest point below the plane winning
    HM_VERT = """
    #version 330
    uniform vec2 lo; uniform vec2 span; uniform float alt; uniform float ymin;
    in vec3 in_pos; in vec3 in_col; out vec3 v_col; out float v_y; out vec2 v_uv;
    void main() { float east = -in_pos.x; float north = in_pos.z; v_y = in_pos.y; v_col = in_col;
        vec2 p = (vec2(east, north) - lo) / span * 2.0 - 1.0; v_uv = (p + 1.0) * 0.5;
        float z = (alt - in_pos.y) / max(alt - ymin, 1e-3);                   // 0 at the plane, 1 at the lowest point: nearest = highest
        gl_Position = vec4(p, z * 2.0 - 1.0, 1.0); gl_PointSize = 1.0; }
    """
    HM_FRAG = """
    #version 330
    uniform float alt; uniform sampler2D cap; uniform int use_cap;
    in vec3 v_col; in float v_y; in vec2 v_uv; layout(location = 0) out vec4 f_col; layout(location = 1) out float f_h;
    void main() { if (v_y > alt) discard; if (use_cap == 1 && v_y > texture(cap, v_uv).r) discard; f_col = vec4(v_col, 1.0); f_h = v_y; }
    """
    hm_prog = ctx.program(vertex_shader=HM_VERT, fragment_shader=HM_FRAG)
    hm_vao = ctx.vertex_array(hm_prog, [(ctx.buffer(P.tobytes()), "3f", "in_pos"), (ctx.buffer(C.tobytes()), "3f", "in_col")])
    ymin = float(P[:, 1].min()); st_headroom = [a.headroom]
    # ---- occupancy of the whole cloud for the free-space test: sorted voxel keys
    VB = 1 << 20; vx = np.floor(east / a.voxel).astype(np.int64) + VB // 2; vy = np.floor(P[:, 1] / a.voxel).astype(np.int64) + VB // 2; vz = np.floor(north / a.voxel).astype(np.int64) + VB // 2
    occ_keys, occ_cnt = np.unique((vx * VB + vy) * VB + vz, return_counts=True); n_all_vox = len(occ_keys)
    all_keys, all_cnt = occ_keys, occ_cnt; ground_keys = occ_keys[occ_cnt >= a.ground_solid]; occ_keys = occ_keys[occ_cnt >= a.solid]
    print(f"{n_all_vox:,} occupied voxels of {a.voxel} m: {len(occ_keys):,} solid (>= {a.solid} points, block the line), {len(ground_keys):,} can be ground (>= {a.ground_solid})", flush=True)
    def occupied(E, Y, Nn):
        k = ((np.floor(E / a.voxel).astype(np.int64) + VB // 2) * VB + (np.floor(Y / a.voxel).astype(np.int64) + VB // 2)) * VB + (np.floor(Nn / a.voxel).astype(np.int64) + VB // 2)
        j = np.minimum(np.searchsorted(occ_keys, k), len(occ_keys) - 1); return occ_keys[j] == k
    ovx = ground_keys // (VB * VB) - VB // 2; ovy = (ground_keys // VB) % VB - VB // 2; ovz = ground_keys % VB - VB // 2        # east, height, north voxel indices of the ground candidates
    cx0, cz0 = int(ovx.min()), int(ovz.min()); ncx, ncz = int(ovx.max()) - cx0 + 1, int(ovz.max()) - cz0 + 1; vy0 = int(ovy.min()); nvy = int(ovy.max()) - vy0 + 1
    # the top of each occupied voxel: the highest point in it (the ground height a traveller stands on)
    allk = (vx * VB + vy) * VB + vz; order = np.argsort(allk, kind="stable"); ks = allk[order]; ys = P[order, 1]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); tops_all = np.maximum.reduceat(ys, starts).astype(np.float32); keys_all = ks[starts]
    vox_top = tops_all[np.searchsorted(keys_all, ground_keys)]
    # the plane through the points of each ground candidate's 3 x 3 x 3 block (75 cm): its normal's vertical
    # component decides whether the voxel faces up.  One voxel alone is too small: a crumpled floor's points inside
    # 25 cm are a blob and the fitted normal is random; over 75 cm the floor is a plane and a facade is still vertical.
    inv_a = np.searchsorted(keys_all, allk); na = len(keys_all)
    Xa = np.stack([east, P[:, 1], north], 1).astype(np.float64)
    M0 = np.bincount(inv_a, minlength=na).astype(np.float64); M1 = np.stack([np.bincount(inv_a, weights=Xa[:, k], minlength=na) for k in range(3)], 1)
    M2 = np.stack([np.bincount(inv_a, weights=Xa[:, i_] * Xa[:, j_], minlength=na) for i_ in range(3) for j_ in range(i_, 3)], 1)     # xx xy xz yy yz zz
    del inv_a, Xa
    P0 = np.zeros(len(ground_keys)); P1 = np.zeros((len(ground_keys), 3)); P2 = np.zeros((len(ground_keys), 6))
    for ddx in (-1, 0, 1):
        for ddy in (-1, 0, 1):
            for ddz in (-1, 0, 1):
                q = ground_keys + ddx * VB * VB + ddy * VB + ddz; j = np.minimum(np.searchsorted(keys_all, q), na - 1); hit = keys_all[j] == q
                P0 += np.where(hit, M0[j], 0); P1 += np.where(hit[:, None], M1[j], 0); P2 += np.where(hit[:, None], M2[j], 0)
    mean = P1 / np.maximum(P0, 1)[:, None]; cov = np.zeros((len(ground_keys), 3, 3)); idx6 = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
    for i_ in range(3):
        for j_ in range(i_, 3):
            cov[:, i_, j_] = cov[:, j_, i_] = P2[:, idx6[(i_, j_)]] / np.maximum(P0, 1) - mean[:, i_] * mean[:, j_]
    cov += np.eye(3) * 1e-8; evals, evecs = np.linalg.eigh(cov); vox_up = np.abs(evecs[:, 1, 0])                     # smallest eigenvector's vertical component
    del allk, order, ks, ys, starts, tops_all, keys_all, M0, M1, M2, P0, P1, P2, cov, evals, evecs
    def build_nodes():
        """Walkable ground, independent of the view: every surface voxel (occupied, free directly above) is a node, a floor,
        a roof, a crate top, a street under a bridge and the bridge, each at its own ground height."""
        # ground = an occupied voxel with --ground-clear of free voxels above it: a floor, a step, a crate top, a roof, but
        # not the face of a wall, whose every voxel has more wall above it.  The traveller's own clearance along a step is
        # the step test's job (its straight line at 1.3 m above the ground must cross nothing).
        k = max(1, int(np.ceil(a.ground_clear / a.voxel))); O = np.zeros((nvy + k + 1, ncz, ncx), bool); O[ovy - vy0, ovz - cz0, ovx - cx0] = True
        # the air above a ground voxel must hold fewer points in total than one solid voxel: a lone stray over a floor
        # passes (fog does not take the floor away), the face of a wall does not (its sparse voxels add up)
        ax = all_keys // (VB * VB) - VB // 2; ay = (all_keys // VB) % VB - VB // 2; az = all_keys % VB - VB // 2
        ins = (ax >= cx0) & (ax < cx0 + ncx) & (az >= cz0) & (az < cz0 + ncz) & (ay >= vy0) & (ay < vy0 + nvy + k + 1)
        Cn = np.zeros(O.shape, np.int32); Cn[ay[ins] - vy0, az[ins] - cz0, ax[ins] - cx0] = all_cnt[ins]
        S = np.concatenate([np.zeros((1, ncz, ncx), np.int32), np.cumsum(Cn, axis=0, dtype=np.int32)]); zs = np.arange(nvy)
        above = S[zs + 1 + k] - S[zs + 1]; walk = O[:nvy] & (above < a.solid)
        # the face of a wall, however sparse, has wall directly above AND directly below the same voxel; a floor or a
        # tread has neither.  Any occupied voxel counts here, density is not the question.
        Oa = np.zeros(O.shape, bool); Oa[ay[ins] - vy0, az[ins] - cz0, ax[ins] - cx0] = True
        Sa = np.concatenate([np.zeros((1, ncz, ncx), np.int32), np.cumsum(Oa, axis=0, dtype=np.int32)])
        up2 = Sa[np.minimum(zs + 3, Oa.shape[0])] - Sa[zs + 1]; dn2 = Sa[zs] - Sa[np.maximum(zs - 2, 0)]
        walk &= ~((up2 > 0) & (dn2 > 0))
        # support: ground within one voxel of height in most neighbouring columns (a surface), else it is the edge of
        # something or a face seen on edge, and the traveller would climb it
        if a.support > 0:
            band = walk[:-1] | walk[1:]; band = np.concatenate([walk[:1] | walk[1:2], band])                     # ground at z or z+1 ... simpler: any ground within z-1..z+1
            W = walk.astype(np.int8); near = np.zeros_like(W); near[1:] += W[:-1]; near += W; near[:-1] += W[1:]; near = near > 0            # ground within one voxel of height, per column
            cnt_n = np.zeros(walk.shape, np.int8)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    sh = np.zeros_like(near); ys_, ye_ = max(0, dy), ncz + min(0, dy); xs_, xe_ = max(0, dx), ncx + min(0, dx)
                    sh[:, ys_:ye_, xs_:xe_] = near[:, ys_ - dy:ye_ - dy, xs_ - dx:xe_ - dx]; cnt_n += sh
            walk &= cnt_n >= a.support
        wz, wr, wc = np.nonzero(walk); key = ((wc + cx0 + VB // 2) * VB + (wz + vy0 + VB // 2)) * VB + (wr + cz0 + VB // 2)
        j = np.searchsorted(ground_keys, key); h = vox_top[j]
        faces_up = vox_up[j] >= math.cos(math.radians(a.max_slope)); wz, wr, wc, h = wz[faces_up], wr[faces_up], wc[faces_up], h[faces_up]
        n_raw = len(wz)
        if a.fill > 0:
            # holes in the ground: an empty column within the fill radius takes the layers of the nearest column that has any
            from scipy import ndimage
            has = np.zeros((ncz, ncx), bool); has[wr, wc] = True
            dist, (iy, ix) = ndimage.distance_transform_edt(~has, return_indices=True); tr, tc = np.nonzero((~has) & (dist * a.voxel <= a.fill))
            colidx = wr.astype(np.int64) * ncx + wc; order = np.argsort(colidx, kind="stable"); cs = colidx[order]
            src_col = iy[tr, tc].astype(np.int64) * ncx + ix[tr, tc]; lo_ = np.searchsorted(cs, src_col); hi_ = np.searchsorted(cs, src_col, side="right"); cnt = hi_ - lo_
            tot = int(cnt.sum()); rep_t = np.repeat(np.arange(len(tr)), cnt); within = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt); src_nodes = order[lo_[rep_t] + within]
            wc = np.concatenate([wc, tc[rep_t]]); wr = np.concatenate([wr, tr[rep_t]]); wz = np.concatenate([wz, wz[src_nodes]]); h = np.concatenate([h, h[src_nodes]])
        print(f"ground voxels: {n_raw:,} before the fill, {len(wz):,} after", flush=True)
        return dict(col=wc, row=wr, z=wz, h=h, key=(wr.astype(np.int64) * ncx + wc) * 4096 + wz, n=len(wz))
    def build_nav_graph(nodes):
        """Steps between neighbouring columns' layers: climb and drop within limits, the traveller's straight line free."""
        from scipy.sparse import coo_matrix
        t = time.time(); col, row, z, h = nodes["col"], nodes["row"], nodes["z"], nodes["h"]; keys = nodes["key"]; order = np.argsort(keys); ks = keys[order]
        D_up = int(np.ceil(a.max_climb / a.voxel)) + 1; D_dn = int(np.ceil(a.max_drop / a.voxel)) + 1
        src = []; dst = []; wgt = []; tested = 0
        dirs = [(dy, dx) for dy in range(-a.stride, a.stride + 1) for dx in range(-a.stride, a.stride + 1) if (dy, dx) != (0, 0) and max(abs(dy), abs(dx)) <= a.stride]
        for dy, dx in dirs:
            reach = max(abs(dy), abs(dx)); climb_lim = a.max_climb * reach; D_up = int(np.ceil(climb_lim / a.voxel)) + 1     # the climb limit grows with the stride in cells (a diagonal is not a longer ladder)
            for dz in range(-D_dn, D_up + 1):
                r2 = row + dy; c2 = col + dx; z2 = z + dz; ok = (r2 >= 0) & (r2 < ncz) & (c2 >= 0) & (c2 < ncx) & (z2 >= 0) & (z2 < nvy)
                k2 = (r2.astype(np.int64) * ncx + c2) * 4096 + z2; j = np.minimum(np.searchsorted(ks, k2), len(ks) - 1); hit = ok & (ks[j] == k2); jb = order[j[hit]]; ia = np.flatnonzero(hit)
                rise = h[jb] - h[ia]; fine = (rise <= climb_lim) & (-rise <= a.max_drop); ia = ia[fine]; jb = jb[fine]
                if not len(ia):
                    continue
                pa = np.stack([(col[ia] + cx0 + 0.5) * a.voxel, h[ia] + a.agent_h, (row[ia] + cz0 + 0.5) * a.voxel], 1); pb = np.stack([(col[jb] + cx0 + 0.5) * a.voxel, h[jb] + a.agent_h, (row[jb] + cz0 + 0.5) * a.voxel], 1)
                seg = np.linalg.norm(pb - pa, axis=1); nsamp = int(np.ceil(seg.max() / a.voxel)) + 2; free = np.ones(len(ia), bool)
                for q in range(nsamp):
                    pt = pa + (pb - pa) * (q / (nsamp - 1)); free &= ~occupied(pt[:, 0], pt[:, 1], pt[:, 2])
                tested += len(ia); src.append(ia[free]); dst.append(jb[free]); wgt.append(seg[free])
        src = np.concatenate(src); dst = np.concatenate(dst); wgt = np.concatenate(wgt)
        return coo_matrix((wgt, (src, dst)), shape=(nodes["n"], nodes["n"])).tocsr(), f"{len(src):,} steps of {tested:,} tested, {nodes['n']:,} ground voxels, {time.time() - t:.1f}s"
    nodes = build_nodes(); nav_graph, nav_graph_note = build_nav_graph(nodes); print("navigation graph:", nav_graph_note, flush=True)
    node_order = np.argsort(nodes["key"]); node_keys_sorted = nodes["key"][node_order]
    if a.batch:
        from scipy.sparse.csgraph import dijkstra
        rng = np.random.default_rng(0); low = np.flatnonzero(nodes["h"] < 1.5); exc = []; fails = 0
        for t_ in range(a.batch):
            i0, i1 = rng.choice(low, 2); dist, pred = dijkstra(nav_graph, directed=True, indices=int(i0), return_predecessors=True)
            if not np.isfinite(dist[i1]):
                fails += 1; continue
            c = int(i1); hs = []
            while c >= 0:
                hs.append(nodes["h"][c]); c = pred[c]
            hs = np.array(hs); exc.append(hs.max() - max(hs[0], hs[-1]))
        exc = np.array(exc); print(f"batch: {a.batch} street-level pairs, {fails} unreachable; rise above both ends: median {np.median(exc):.2f} m, p90 {np.percentile(exc, 90):.2f}, max {exc.max():.2f}; routes rising > 2 m above their ends: {(exc > 2).sum()}", flush=True); sys.exit(0)
    def node_at(east, north, h_hint, tol=0.6):
        """The ground layer at a column nearest the clicked surface height."""
        c = int(np.floor(east / a.voxel)) - cx0; r = int(np.floor(north / a.voxel)) - cz0
        if not (0 <= c < ncx and 0 <= r < ncz):
            return None
        base = (r * ncx + c) * 4096; lo_ = np.searchsorted(node_keys_sorted, base); hi_ = np.searchsorted(node_keys_sorted, base + 4096)
        cand = node_order[lo_:hi_]
        if not len(cand):
            return None
        d = np.abs(nodes["h"][cand] - h_hint); j = int(np.argmin(d)); return int(cand[j]) if d[j] <= tol else None
    def ground_cap(alt):
        """Per voxel column, the top of the highest voxel below the plane that has the traveller's height of free voxels
        above it: the ground under the traveller.  Overhead things, sills, signs, lintels, are walked past.  Returns the cap
        height per column (east col, north row) and the column grid's origin; -inf where no such ground."""
        k = int(np.ceil(a.agent_h / a.voxel)); zmax = int(np.ceil(alt / a.voxel)); nzz = zmax - vy0 + k + 1
        sel = (ovy >= vy0) & (ovy < vy0 + nzz)
        O = np.zeros((nzz, ncz, ncx), bool); O[ovy[sel] - vy0, ovz[sel] - cz0, ovx[sel] - cx0] = True
        S = np.concatenate([np.zeros((1, ncz, ncx), np.int32), np.cumsum(O, axis=0, dtype=np.int32)])                 # S[z] = occupied count in [0, z)
        zs = np.arange(nzz); above = S[np.minimum(zs + 1 + k, nzz)] - S[zs + 1]                                         # occupied voxels in (z, z + k]
        walk = O & (above == 0) & ((zs + vy0) < zmax)[:, None, None]
        top = (walk * (zs + 1)[:, None, None]).max(axis=0) - 1                                                       # highest walkable z, -1 none
        cap = np.where(top >= 0, (top + vy0 + 1) * a.voxel, -np.inf).astype(np.float32); return cap
    nav = dict(start=None, end=None, path=None, note="", H=None, have=None, lo=None, cell=None, dims=None, vao=None, markers=None)
    if a.start:
        nav["start"] = np.array([float(v) for v in a.start.split(",")])
    if a.end:
        nav["end"] = np.array([float(v) for v in a.end.split(",")])
    ISO_VERT = """
    #version 330
    uniform mat4 mvp; uniform float psize; in vec3 in_pos; in vec3 in_col; out vec3 v_pos; out vec3 v_col;
    void main() { v_pos = in_pos; v_col = in_col; gl_Position = mvp * vec4(in_pos, 1.0); gl_PointSize = psize; }
    """
    ISO_FRAG = """
    #version 330
    uniform float alpha; uniform int lit; in vec3 v_pos; in vec3 v_col; out vec4 f_col;
    void main() { vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos))); float s = lit == 1 ? 0.5 + 0.5 * abs(dot(n, normalize(vec3(0.3, 1.0, 0.2)))) : 1.0; f_col = vec4(v_col * s, alpha); }
    """
    iso_prog = ctx.program(vertex_shader=ISO_VERT, fragment_shader=ISO_FRAG)
    iso = dict(vao=None, vbo_p=None, vbo_c=None, ibo=None, ntri=0, plane=None, fbo=None, dims=None)
    def turbo(t):
        t = np.clip(t, 0, 1)[..., None]; r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1); b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1); return np.concatenate([r, g, b], -1).astype(np.float32)
    # the height map covers the whole map's footprint (2 m margin), whatever the zoom: the cell grows if 1024 cells will not span it
    ext_lo = np.array([east.min() - 2, north.min() - 2], np.float64); ext_span = np.array([east.max() - east.min() + 4, north.max() - north.min() + 4], np.float64)
    def build_height_map(fw, fh):
        from scipy import ndimage
        lo = ext_lo; span = ext_span; cell = max(a.cell, span.max() / 1024)
        nx = int(max(16, round(span[0] / cell))); ny = int(max(16, round(span[1] / cell)))
        if iso["dims"] != (nx, ny):
            if iso["fbo"] is not None:
                iso["fbo"].release()
            iso["fbo"] = ctx.framebuffer(color_attachments=[ctx.texture((nx, ny), 3), ctx.texture((nx, ny), 1, dtype="f4")], depth_attachment=ctx.depth_texture((nx, ny))); iso["dims"] = (nx, ny)
        fbo = iso["fbo"]; fbo.use(); ctx.viewport = (0, 0, nx, ny); fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        fbo.color_attachments[1].write(np.full((ny, nx), -1e9, np.float32).tobytes())
        hm_prog["lo"].value = (float(lo[0]), float(lo[1])); hm_prog["span"].value = (float(span[0]), float(span[1])); hm_prog["alt"].value = st["alt"]; hm_prog["ymin"].value = ymin
        if st_headroom[0]:
            capv = ground_cap(st["alt"])                                                          # on the voxel column grid
            ce = np.clip(((lo[0] + (np.arange(nx) + 0.5) * span[0] / nx) / a.voxel).astype(np.int64) - cx0, 0, ncx - 1)
            cn = np.clip(((lo[1] + (np.arange(ny) + 0.5) * span[1] / ny) / a.voxel).astype(np.int64) - cz0, 0, ncz - 1)
            capg = np.where(np.isfinite(capv[cn][:, ce]), capv[cn][:, ce], -1e9).astype(np.float32)
            if iso.get("cap_tex") is None or iso["cap_tex"].size != (nx, ny):
                if iso.get("cap_tex") is not None:
                    iso["cap_tex"].release()
                iso["cap_tex"] = ctx.texture((nx, ny), 1, dtype="f4"); iso["cap_tex"].filter = (moderngl.NEAREST, moderngl.NEAREST)
            iso["cap_tex"].write(capg.tobytes()); iso["cap_tex"].use(location=3); hm_prog["cap"].value = 3; hm_prog["use_cap"].value = 1
        else:
            hm_prog["use_cap"].value = 0
        hm_vao.render(moderngl.POINTS)
        Hm = np.frombuffer(fbo.color_attachments[1].read(), np.float32).reshape(ny, nx).copy(); col = np.frombuffer(fbo.color_attachments[0].read(), np.uint8).reshape(ny, nx, 3).astype(np.float32) / 255.0
        ctx.screen.use()
        have = Hm > -1e8; Hm[~have] = -1e9
        r_cells = int(round(st["radius"] / cell)); st["cell_eff"] = cell
        if r_cells > 0:
            yy, xx = np.mgrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]; disc = (xx * xx + yy * yy) <= r_cells * r_cells
            Hd = ndimage.maximum_filter(Hm, footprint=disc, mode="nearest"); have_d = Hd > -1e8
            # the colour travels with the height it came from, approximately: the colour of the cell nearest in height within the disc
            col_d = col.copy()
            if st["by_colour"]:
                for k in range(3):
                    col_d[..., k] = ndimage.maximum_filter(np.where(have, col[..., k] + 0.0, 0.0), footprint=disc, mode="nearest")
            Hm, have, col = Hd, have_d, col_d
        if st["fill"] and a.fill > 0 and (~have).any() and have.any():
            # a hole takes the nearest cell that has a surface, if one lies within the fill radius: the point check widened until it hits
            dist, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True); near = (~have) & (dist * cell <= a.fill)
            Hm = np.where(near, Hm[iy, ix], Hm); col = np.where(near[..., None], col[iy, ix], col); have = have | near
        # the terrain mesh: one vertex per cell, triangles where all three corners have a surface
        e = lo[0] + (np.arange(nx) + 0.5) * span[0] / nx; nn = lo[1] + (np.arange(ny) + 0.5) * span[1] / ny
        E, Nn = np.meshgrid(e, nn); V = np.stack([-E, np.where(have, Hm, ymin), Nn], -1).astype(np.float32)             # back to the files' mirrored x for the shared camera
        lo_h, hi_h = (np.percentile(Hm[have], [2, 98]) if have.any() else (0, 1)); ramp = turbo((Hm - lo_h) / max(hi_h - lo_h, 1e-3))
        Cc = (col if st["by_colour"] else ramp).astype(np.float32); Cc[~have] = 0; iso["colours"] = Cc.copy()
        idx = np.arange(nx * ny).reshape(ny, nx); i00 = idx[:-1, :-1]; i10 = idx[:-1, 1:]; i01 = idx[1:, :-1]; i11 = idx[1:, 1:]
        ok = have[:-1, :-1] & have[:-1, 1:] & have[1:, :-1] & have[1:, 1:]
        tris = np.concatenate([np.stack([i00[ok], i10[ok], i11[ok]], 1), np.stack([i00[ok], i11[ok], i01[ok]], 1)]).astype(np.uint32)
        for key in ("vao", "vbo_p", "vbo_c", "ibo"):
            if iso[key] is not None:
                iso[key].release()
        iso["vbo_p"] = ctx.buffer(V.reshape(-1, 3).tobytes()); iso["vbo_c"] = ctx.buffer(Cc.reshape(-1, 3).tobytes()); iso["ibo"] = ctx.buffer(tris.tobytes())
        iso["vao"] = ctx.vertex_array(iso_prog, [(iso["vbo_p"], "3f", "in_pos"), (iso["vbo_c"], "3f", "in_col")], iso["ibo"], index_element_size=4); iso["ntri"] = len(tris)
        # the view plane as a faint sheet
        q = np.array([[-lo[0], st["alt"], lo[1]], [-(lo[0] + span[0]), st["alt"], lo[1]], [-(lo[0] + span[0]), st["alt"], lo[1] + span[1]], [-lo[0], st["alt"], lo[1] + span[1]]], np.float32)
        pq = q[[0, 1, 2, 0, 2, 3]]; cq = np.full((6, 3), 0.6, np.float32)
        if iso["plane"] is not None:
            iso["plane"].release()
        iso["plane"] = ctx.vertex_array(iso_prog, [(ctx.buffer(pq.tobytes()), "3f", "in_pos"), (ctx.buffer(cq.tobytes()), "3f", "in_col")])
        nav.update(H=Hm.copy(), have=have.copy(), lo=lo.copy(), cell=cell, dims=(nx, ny), span=span.copy())
        st["dirty"] = False; return nx, ny, int(have.sum())
    def cell_of(pt):
        if nav["lo"] is None:
            return None
        cx = int((pt[0] - nav["lo"][0]) / nav["cell"]); cy = int((pt[1] - nav["lo"][1]) / nav["cell"]); nx, ny = nav["dims"]
        return (cy, cx) if 0 <= cx < nx and 0 <= cy < ny else None
    def plan_path():
        from scipy.sparse.csgraph import dijkstra
        nav["path"] = None
        if nav["start"] is None or nav["end"] is None:
            build_path_vao([]); return
        i0 = nav.get("start_node"); i1 = nav.get("end_node")
        if i0 is None or i1 is None:
            nav["note"] = "a point is not on walkable ground (no layer within 0.6 m of the clicked surface)"; build_path_vao([]); return
        t = time.time(); dist, pred = dijkstra(nav_graph, directed=True, indices=i0, return_predecessors=True)
        if a.dump_reach:
            np.save(a.dump_reach, np.stack([(nodes["col"] + cx0 + 0.5) * a.voxel, nodes["h"], (nodes["row"] + cz0 + 0.5) * a.voxel, np.isfinite(dist).astype(np.float32)], 1))
        if not np.isfinite(dist[i1]):
            nav["note"] = f"no path ({int(np.isfinite(dist).sum()):,} ground voxels reachable from the start; {nav_graph_note})"; build_path_vao([]); return
        cells = []; c = i1
        while c >= 0:
            cells.append(c); c = pred[c]
        cells.reverse(); cells = np.array(cells)
        pts = np.stack([(nodes["col"][cells] + cx0 + 0.5) * a.voxel, nodes["h"][cells] + 0.12, (nodes["row"][cells] + cz0 + 0.5) * a.voxel], 1); nav["path"] = pts
        nav["note"] = f"path {dist[i1]:.1f} m over {len(cells)} steps, climbs {float(np.clip(np.diff(pts[:, 1]), 0, None).sum()):.1f} m ({(time.time() - t) * 1000:.0f} ms)"; build_path_vao(pts)
        if a.dump_path:
            np.save(a.dump_path, pts)
    def build_path_vao(pts):
        for key in ("vao", "markers"):
            if nav[key] is not None:
                nav[key].release(); nav[key] = None
        marks = []; mcol = []
        for key, col in (("start", (0.2, 1.0, 0.3)), ("end", (1.0, 0.3, 0.3))):
            if nav[key] is not None:
                if nav.get(key + "_y") is None and nav["H"] is not None:                    # fixed at placement: the surface clicked, as it was then
                    c = cell_of(nav[key]); nav[key + "_y"] = (nav["H"][c] + 0.04) if (c is not None and nav["have"][c]) else st["alt"]
                if nav.get(key + "_y") is not None:
                    marks.append([-nav[key][0], nav[key + "_y"], nav[key][1]]); mcol.append(col)
        if marks:
            nav["markers"] = ctx.vertex_array(iso_prog, [(ctx.buffer(np.array(marks, np.float32).tobytes()), "3f", "in_pos"), (ctx.buffer(np.array(mcol, np.float32).tobytes()), "3f", "in_col")])
        if len(pts):
            V = np.stack([-pts[:, 0], pts[:, 1], pts[:, 2]], 1).astype(np.float32); Cc = np.tile(np.array([1.0, 0.9, 0.2], np.float32), (len(V), 1))
            nav["vao"] = ctx.vertex_array(iso_prog, [(ctx.buffer(V.tobytes()), "3f", "in_pos"), (ctx.buffer(Cc.tobytes()), "3f", "in_col")])
    # ---- picking: the terrain's cell index rendered under the cursor
    PICK_VERT = """
    #version 330
    uniform mat4 mvp; uniform float psize; in vec3 in_pos; in vec3 in_col; flat out vec3 v_col;      // flat: the index must not blend across a triangle
    void main() { v_col = in_col; gl_Position = mvp * vec4(in_pos, 1.0); gl_PointSize = psize; }
    """
    PICK_FRAG = """
    #version 330
    flat in vec3 v_col; out vec4 f_col;
    void main() { f_col = vec4(v_col, 1.0); }
    """
    pick_prog = ctx.program(vertex_shader=PICK_VERT, fragment_shader=PICK_FRAG); pick = dict(fbo=None, size=None, vao=None, vbo_c=None)
    def pick_surface(mx, my, fw, fh):
        if iso["vbo_p"] is None or nav["dims"] is None:
            return None
        nx, ny = nav["dims"]; n = nx * ny
        if pick["size"] != (fw, fh):
            if pick["fbo"] is not None:
                pick["fbo"].release()
            pick["fbo"] = ctx.framebuffer(color_attachments=[ctx.texture((fw, fh), 4)], depth_attachment=ctx.depth_texture((fw, fh))); pick["size"] = (fw, fh)
        if pick["vbo_c"] is None or pick.get("n") != n:
            idx = np.arange(n, dtype=np.uint32) + 1; enc = np.stack([(idx & 255), ((idx >> 8) & 255), ((idx >> 16) & 255)], 1).astype(np.float32) / 255.0
            if pick["vbo_c"] is not None:
                pick["vbo_c"].release()
            pick["vbo_c"] = ctx.buffer(enc.tobytes()); pick["n"] = n
        if pick["vao"] is not None:
            pick["vao"].release()
        pick["vao"] = ctx.vertex_array(pick_prog, [(iso["vbo_p"], "3f", "in_pos"), (pick["vbo_c"], "3f", "in_col")], iso["ibo"], index_element_size=4)
        pick["fbo"].use(); ctx.viewport = (0, 0, fw, fh); pick["fbo"].clear(0, 0, 0, 0, depth=1.0); pick_prog["mvp"].write(iso_mvp(fw, fh).T.tobytes()); pick_prog["psize"].value = 1.0; pick["vao"].render(moderngl.TRIANGLES)
        px = int(mx); py = int(fh - 1 - my); data = np.frombuffer(pick["fbo"].read(viewport=(max(0, px), max(0, py), 1, 1), components=4), np.uint8); ctx.screen.use()
        k = int(data[0]) + (int(data[1]) << 8) + (int(data[2]) << 16)          # exact: each channel is a whole byte, passed flat
        if k == 0:
            return None
        k -= 1; cy, cx = divmod(k, nx); return np.array([nav["lo"][0] + (cx + 0.5) * nav["cell"], nav["lo"][1] + (cy + 0.5) * nav["cell"]])
    def iso_mvp(fw, fh):
        """Orthographic isometric: turn by yaw about the vertical, look down by elev; the scale is the plan's pixels per metre."""
        cy, sy, ce, se = math.cos(st["yaw"]), math.sin(st["yaw"]), math.cos(st["elev"]), math.sin(st["elev"])
        # world (mirrored x, y up, z north) -> camera: right = (cos yaw, 0, -sin yaw) in (east, north) terms; east = -x
        R = np.array([[-cy, 0, -sy], [-sy * se, ce, cy * se], [sy * ce, se, -cy * ce]], np.float64)          # rows: right, up, back (toward the viewer)
        c = np.array([-st["centre"][0], st["alt"] - 2.0, st["centre"][1]])
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ c
        sx = 2 * st["ppm"] / fw; sz = 2 * st["ppm"] / fh; O = np.diag([sx, sz, -1.0 / 400.0, 1.0]); O[2, 3] = 0.0
        return (O @ M).astype(np.float32)
    def on_scroll(w, dx, dy):
        if glfw.get_key(w, glfw.KEY_LEFT_CONTROL) == glfw.PRESS:
            st["ppm"] = max(0.5, min(400.0, st["ppm"] * (1.15 ** dy)))
        else:
            st["alt"] += dy * (0.5 if glfw.get_key(w, glfw.KEY_LEFT_SHIFT) == glfw.PRESS else 0.1); st["dirty"] = True
    def on_key(w, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE: glfw.set_window_should_close(w, True)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD): st["ppm"] = min(400.0, st["ppm"] * 1.3)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT): st["ppm"] = max(0.5, st["ppm"] / 1.3)
        elif key == glfw.KEY_LEFT_BRACKET:
            if st["iso"]: st["radius"] = 0.0 if st["radius"] <= a.cell * 1.01 else max(0.0, st["radius"] / 1.4); st["dirty"] = True
            else: st["thick"] = max(0.02, st["thick"] / 1.4)
        elif key == glfw.KEY_RIGHT_BRACKET:
            if st["iso"]: st["radius"] = a.cell if st["radius"] < a.cell else min(20.0, st["radius"] * 1.4); st["dirty"] = True
            else: st["thick"] = min(50.0, st["thick"] * 1.4)
        elif key == glfw.KEY_TAB: st["iso"] = not st["iso"]; st["dirty"] = True
        elif key == glfw.KEY_C: st["by_colour"] = not st["by_colour"]; st["dirty"] = True
        elif key == glfw.KEY_F: st["fill"] = not st["fill"]; st["dirty"] = True
        elif key == glfw.KEY_G: st_headroom[0] = not st_headroom[0]; st["dirty"] = True
        elif key == glfw.KEY_P: st["play"] = not st["play"]
        elif key == glfw.KEY_R: st.update(alt=a.alt, thick=a.thick, ppm=a.ppm, centre=c0.copy(), radius=a.radius, yaw=math.radians(45), elev=math.radians(35), dirty=True)
    def place(mx, my, shift):
        """A right click: on the visible surface in the height-map view, on the ground under the cursor in the plan."""
        try:
            fw, fh = glfw.get_framebuffer_size(win); ww, wh = glfw.get_window_size(win); fx = mx * fw / max(ww, 1); fy = my * fh / max(wh, 1)
            if st["iso"]:
                hit = pick_surface(fx, fy, fw, fh)
            else:
                hit = st["centre"] + np.array([fx - fw / 2, fh / 2 - fy], np.float64) / st["ppm"]
                if nav["H"] is None:
                    build_height_map(fw, fh)
            if hit is None:
                nav["note"] = "no surface under the cursor"; return
            key = "end" if shift else "start"; nav[key] = np.asarray(hit, np.float64); c = cell_of(nav[key]); h_vis = float(nav["H"][c]) if (c is not None and nav["have"][c]) else st["alt"]
            nav[key + "_y"] = h_vis + 0.04; nav[key + "_node"] = node_at(hit[0], hit[1], h_vis); plan_path()
            if nav["path"] is None and not nav["note"].startswith("no path"):
                nav["note"] = ("end" if shift else "start") + f" placed at east {hit[0]:.1f} north {hit[1]:.1f}" + ("" if nav["start"] is not None and nav["end"] is not None else "; place the other")
        except Exception as e:
            import traceback; traceback.print_exc(); nav["note"] = f"click failed: {e!r}"
    def on_button(w, b, action, mods):
        if b == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS:
            mx, my = glfw.get_cursor_pos(w); place(mx, my, bool(mods & glfw.MOD_SHIFT)); return
        st["drag"] = glfw.get_cursor_pos(w) if (b == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS) else None
    def on_move(w, x, y):
        if st["drag"] is not None:
            x0, y0 = st["drag"]
            if st["iso"]:
                st["yaw"] += (x - x0) * 0.005; st["elev"] = max(math.radians(5), min(math.radians(89), st["elev"] + (y - y0) * 0.005))
            else:
                st["centre"] = st["centre"] - np.array([(x - x0), -(y - y0)], np.float32) / st["ppm"]
            st["drag"] = (x, y)
    glfw.set_scroll_callback(win, on_scroll); glfw.set_key_callback(win, on_key); glfw.set_mouse_button_callback(win, on_button); glfw.set_cursor_pos_callback(win, on_move)
    fw_last = [0, 0]
    def draw_frame():
        now = time.time(); dt = 1 / 60
        fw, fh = glfw.get_framebuffer_size(win); fw_last[0] = fw; fw_last[1] = fh
        if st["iso"]:
            v = 0.6 * dt * fw / st["ppm"]
            ey, ex = math.cos(st["yaw"]), math.sin(st["yaw"])
            if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS: st["centre"] = st["centre"] + np.array([ex, ey], np.float32) * v; st["dirty"] = True
            if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS: st["centre"] = st["centre"] - np.array([ex, ey], np.float32) * v; st["dirty"] = True
            if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS: st["centre"] = st["centre"] + np.array([ey, -ex], np.float32) * v; st["dirty"] = True
            if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS: st["centre"] = st["centre"] - np.array([ey, -ex], np.float32) * v
            if st["dirty"] and (now - st["t_hm"] > 0.15 or a.shot):
                st["t_hm"] = now; build_height_map(fw, fh)
            ctx.viewport = (0, 0, fw, fh); ctx.clear(0.03, 0.03, 0.04)
            if iso["vao"] is not None:
                mvp = iso_mvp(fw, fh); iso_prog["mvp"].write(mvp.T.tobytes()); iso_prog["alpha"].value = 1.0; iso_prog["lit"].value = 1; iso_prog["psize"].value = 1.0; ctx.disable(moderngl.BLEND); iso["vao"].render(moderngl.TRIANGLES)
                # the path: solid where it is in view, faint where a surface above it covers it (a lower turn of a stair
                # under its upper turn), so a hidden stretch reads as hidden, not as tunnelling
                iso_prog["lit"].value = 0
                for depth_on, alpha in ((True, 1.0), (False, 0.22)):
                    (ctx.enable if depth_on else ctx.disable)(moderngl.DEPTH_TEST); ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA; iso_prog["alpha"].value = alpha
                    if nav["vao"] is not None:
                        iso_prog["psize"].value = 5.0; nav["vao"].render(moderngl.LINE_STRIP); nav["vao"].render(moderngl.POINTS)
                    if nav["markers"] is not None:
                        iso_prog["psize"].value = 16.0; nav["markers"].render(moderngl.POINTS)
                    ctx.disable(moderngl.BLEND)
                ctx.enable(moderngl.DEPTH_TEST)
                ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA; iso_prog["alpha"].value = 0.18; iso_prog["lit"].value = 0; iso["plane"].render(moderngl.TRIANGLES); ctx.disable(moderngl.BLEND)
        else:
            ctx.viewport = (0, 0, fw, fh)
            prog["centre"].value = (float(st["centre"][0]), float(st["centre"][1])); prog["ppm"].value = st["ppm"]; prog["half_px"].value = (fw / 2, fh / 2)
            prog["alt"].value = st["alt"]; prog["thick"].value = st["thick"]; prog["psize"].value = a.point_size
            ctx.clear(0.03, 0.03, 0.04); vao.render(moderngl.POINTS)
            if nav["path"] is not None or nav["markers"] is not None:
                # the path and markers in plan coordinates through the plan program: reuse the iso program with an orthographic top-down matrix
                top = np.array([[-2 * st["ppm"] / fw, 0, 0, 2 * st["ppm"] / fw * st["centre"][0]], [0, 0, 2 * st["ppm"] / fh, -2 * st["ppm"] / fh * st["centre"][1]], [0, 0, 0, -0.5], [0, 0, 0, 1]], np.float32)
                iso_prog["mvp"].write(top.T.tobytes()); iso_prog["alpha"].value = 1.0; iso_prog["lit"].value = 0; ctx.disable(moderngl.DEPTH_TEST)
                if nav["vao"] is not None: iso_prog["psize"].value = 5.0; nav["vao"].render(moderngl.LINE_STRIP); nav["vao"].render(moderngl.POINTS)
                if nav["markers"] is not None: iso_prog["psize"].value = 16.0; nav["markers"].render(moderngl.POINTS)
                ctx.enable(moderngl.DEPTH_TEST)

    last = time.time(); t_title = 0.0; frames = 0; t_fps = last; fps = 0.0
    if a.bench:
        def bench(label, n=60):
            glfw.poll_events(); ctx.finish(); t = time.time()
            for i in range(n):
                st["centre"] = st["centre"] + np.array([0.05, 0.0], np.float32); draw_frame(); glfw.swap_buffers(win)
            ctx.finish(); print(f"  {label}: {(time.time() - t) / n * 1000:.1f} ms per frame", flush=True)
    while not glfw.window_should_close(win):
        now = time.time(); dt = now - last; last = now
        if st["play"]:
            st["alt"] += 0.5 * dt; st["dirty"] = True
        draw_frame()
        if (a.start or a.end) and nav["H"] is not None and not st.get("planned_cli"):
            st["planned_cli"] = True
            for key in ("start", "end"):
                if nav[key] is not None:
                    pt = nav[key]
                    if len(pt) > 2:                                                               # east,north,height given: that layer
                        h_vis = float(pt[2]); nav[key] = pt[:2]
                    else:
                        c = cell_of(pt); h_vis = float(nav["H"][c]) if (c is not None and nav["have"][c]) else st["alt"]
                    nav[key + "_y"] = h_vis + 0.04; nav[key + "_node"] = node_at(nav[key][0], nav[key][1], h_vis)
            plan_path(); draw_frame()                                  # points given on the command line are placed once the terrain exists
        if a.bench:
            st["iso"] = False; bench("plan, default zoom"); st["ppm"] *= 6; bench("plan, zoomed in 6x"); st["ppm"] /= 6
            st["iso"] = True; st["dirty"] = True; draw_frame(); bench("height map (terrain built once)"); break
        if a.click and not st.get("clicked"):
            st["clicked"] = True
            for spec in a.click.split(";"):
                parts = spec.split(","); place(float(parts[0]), float(parts[1]), len(parts) > 2 and parts[2] == "s"); print("test click:", nav["note"], "start", nav["start"], "end", nav["end"])
            continue
        if a.shot:
            from PIL import Image
            Image.frombytes("RGB", (fw_last[0], fw_last[1]), ctx.screen.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM).save(a.shot, quality=92); print("->", a.shot, nav["note"]); break
        glfw.swap_buffers(win); glfw.poll_events(); frames += 1
        if now - t_fps > 0.5:
            fps = frames / (now - t_fps); frames = 0; t_fps = now
        if now - t_title > 0.2:
            t_title = now; probe = "point" if st["radius"] <= 0 else "%.2f m cylinder" % st["radius"]
            mode = ("height map%s: probe %s, %.2f m cells%s" % (" (ground with headroom)" if st_headroom[0] else " (top surface)", probe, st.get("cell_eff", a.cell), (", fill to %.1f m" % a.fill) if st["fill"] and a.fill > 0 else "")) if st["iso"] else ("plan: slab %.2f m" % st["thick"])
            glfw.set_window_title(win, f"{os.path.basename(a.ply)}   altitude {st['alt']:+.2f} m   {mode}   {st['ppm']:.1f} px/m   {fps:.0f} fps   centre east {st['centre'][0]:.1f} north {st['centre'][1]:.1f}{'   playing' if st['play'] else ''}" + (f"   |   {nav['note']}" if nav["note"] else ""))
    glfw.terminate()


    glfw.terminate()


if __name__ == "__main__":
    main()
