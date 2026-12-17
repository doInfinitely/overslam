#!/usr/bin/env python3
"""Ground surface from the floor fit, rendered as a solid shape in isometric view.

Takes the floor-fit inliers of a passive capture (floor_clouds.npy), builds a
height field on a regular grid, meshes it as a slab with side skirts, and
draws it from a 30° isometric viewpoint.  Also writes the mesh as a coloured
PLY for view-ply.py.

Per-burst scale correction (default on): each burst's floor points are
rescaled about that burst's camera by CAMERA_H / c, where c is the effective
camera height the floor fit measured, so a burst whose depth scale was 10%
off no longer floats 16 cm above its neighbours.

Usage:
    python render_ground.py --map kingsrow2 [--maps-dir maps]
    python render_ground.py --map kingsrow2 --cell 0.5 --view se --level

Outputs: maps/<map>/ground_iso.png and maps/<map>/ground.ply
World frame: X east, Y up, Z north, spawn floor at y = 0.

Solid-object layer: solid_clouds.npy holds textured samples of things
standing above the floor (written live by the cartographer, or rebuilt by
fit_solids.py from saved frames).  They are gridded on the same cells; a
cell becomes a box when several bursts agree on it (or one burst is very
sure), reaching up to the samples' 90th-percentile height.  Boxes go into
the picture and into solids.ply, which view-ply.py picks up next to
ground.ply (S toggles).  --no-solids leaves them out.
"""
import argparse
import sys
import json
import math
import warnings
from pathlib import Path

import numpy as np

# Windows pipes default to cp1252 and choke on arrows/superscripts in the
# progress lines; keep printing, replacing what the console cannot show.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

CAMERA_H = 1.6

# Single-hue sequential ramp for elevation (dark → light so the surface
# reads as the lit object on the dark page); text/lines in neutral ink.
RAMP_LO = np.array([0x11, 0x4d, 0x4a]) / 255.0   # deep teal
RAMP_HI = np.array([0xcf, 0xf3, 0xee]) / 255.0   # pale aqua
SOLID_HI = np.array([1.00, 0.56, 0.36])   # #ff8f5c: solid cells several bursts agree on
SOLID_LO = np.array([0.64, 0.42, 0.34])   # #a36b57: solid cells seen by one burst only
PAGE_BG = "#181820"
INK     = "#e6e6ea"
INK_2   = "#9a9aa6"


def load_map(md: Path):
    need = ["floor_clouds.npy", "floor_offsets.npy", "burst_poses.npy"]
    for f in need:
        if not (md / f).exists():
            raise SystemExit(f"{md / f} not found — run a passive capture and fit_floor.py first")
    floor = np.load(md / "floor_clouds.npy").astype(np.float64)
    off   = np.load(md / "floor_offsets.npy")
    poses = np.load(md / "burst_poses.npy").astype(np.float64)
    stats = None
    if (md / "burst_floor.json").exists():
        stats = json.loads((md / "burst_floor.json").read_text())
    traj = np.load(md / "trajectory.npy") if (md / "trajectory.npy").exists() else None
    solid = soff = None
    if (md / "solid_clouds.npy").exists() and (md / "solid_offsets.npy").exists():
        solid = np.load(md / "solid_clouds.npy").astype(np.float64)
        soff = np.load(md / "solid_offsets.npy")
    return floor, off, poses, stats, traj, solid, soff


def correct_bursts(floor, off, poses, stats, cam_h, scale_fix=True, level=False):
    """Rescale each burst's floor about its camera so the floor's median
    sits exactly cam_h below the camera (the effective camera height is
    measured as the median camera-to-floor drop, which is robust); then
    optionally shift every burst to the common median height."""
    out = floor.copy()
    N = len(off) - 1
    c_fit = {}
    if stats:
        for s in stats:
            f = s.get("floor")
            if f and f.get("c"):
                c_fit[int(s["burst"])] = float(f["c"])
    report = []
    xform = {}                      # burst -> [scale about the camera, y shift]
    for b in range(N):
        seg = slice(off[b], off[b + 1])
        if off[b + 1] == off[b]:
            continue
        p = poses[b]
        cam = np.array([p[0], cam_h + p[1], p[2]])
        c_med = float(cam[1] - np.median(out[seg, 1]))
        s = 1.0
        if scale_fix and 0.3 * cam_h < c_med < 3.0 * cam_h:
            s = cam_h / c_med
            out[seg] = cam + (out[seg] - cam) * s
        xform[b] = [s, 0.0]
        report.append((b, int(off[b + 1] - off[b]), s, float(np.median(out[seg, 1])),
                       c_med, c_fit.get(b)))
    if level and report:
        target = float(np.median([r[3] for r in report]))
        for r in report:
            b, med = r[0], r[3]
            out[off[b]:off[b + 1], 1] += target - med
            xform[b][1] = target - med
    return out, report, xform


def apply_xform(pts, off, poses, xform, cam_h):
    """Apply the per-burst scale (about the camera) and level shift that
    correct_bursts found for the floor to another per-burst cloud."""
    out = pts.copy()
    for b, (s, dy) in xform.items():
        if b + 1 >= len(off) or off[b + 1] == off[b]:
            continue
        seg = slice(off[b], off[b + 1])
        p = poses[b]
        cam = np.array([p[0], cam_h + p[1], p[2]])
        out[seg] = cam + (out[seg] - cam) * s
        out[seg, 1] += dy
    return out


def pad_grid(H, i0, j0, pts, cell):
    """Grow the height-field grid so it also covers these points."""
    if len(pts) == 0:
        return H, i0, j0
    ci = np.floor(pts[:, 0] / cell).astype(np.int64)
    cj = np.floor(pts[:, 2] / cell).astype(np.int64)
    Hn, W = H.shape
    ni0, nj0 = min(i0, int(ci.min())), min(j0, int(cj.min()))
    ni1, nj1 = max(i0 + W, int(ci.max()) + 1), max(j0 + Hn, int(cj.max()) + 1)
    H2 = np.full((nj1 - nj0, ni1 - ni0), np.nan)
    H2[j0 - nj0:j0 - nj0 + Hn, i0 - ni0:i0 - ni0 + W] = H
    return H2, ni0, nj0


def solid_cells(pts, off, H, i0, j0, cell, min_hits=10, min_bursts=2,
                strong_hits=60, per_burst=5, poses=None, clear_r=0.5):
    """Grid the standing samples on the ground grid.  A cell is solid when
    at least min_bursts bursts each put per_burst samples in it and the
    total reaches min_hits, or when one burst alone puts strong_hits
    there.  Cells within clear_r of the walked path are never solid: the
    player stood there.  Returns (solid bool, top = 80th-percentile
    sample height, n_bursts agreeing), all (Hn, W)."""
    Hn, W = H.shape
    ci = np.floor(pts[:, 0] / cell).astype(np.int64) - i0
    cj = np.floor(pts[:, 2] / cell).astype(np.int64) - j0
    ok = (ci >= 0) & (ci < W) & (cj >= 0) & (cj < Hn)
    hits = np.zeros((Hn, W), int); nb = np.zeros((Hn, W), int)
    np.add.at(hits, (cj[ok], ci[ok]), 1)
    for b in range(len(off) - 1):
        if off[b + 1] == off[b]:
            continue
        m = ok.copy(); m[:off[b]] = False; m[off[b + 1]:] = False
        if not m.any():
            continue
        hb = np.zeros((Hn, W), int); np.add.at(hb, (cj[m], ci[m]), 1)
        nb += (hb >= per_burst)
    solid = ((hits >= min_hits) & (nb >= min_bursts)) | (hits >= strong_hits)
    if poses is not None and len(poses) and clear_r > 0:
        # points every 10 cm along the path, then a disc of clear_r around each
        P = np.asarray(poses)[:, [0, 2]]
        walk = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.1)))
            walk.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
        walk = np.concatenate([np.atleast_2d(w) for w in walk])
        jj, ii = np.nonzero(solid)
        cx_ = (i0 + ii + 0.5) * cell; cz_ = (j0 + jj + 0.5) * cell
        for wx, wz in walk:
            near = (cx_ - wx) ** 2 + (cz_ - wz) ** 2 < clear_r ** 2
            solid[jj[near], ii[near]] = False
    top = np.full((Hn, W), np.nan)
    idx = (cj * W + ci)[ok]; ys = pts[ok, 1]
    order = np.argsort(idx, kind="stable"); idx_s, ys = idx[order], ys[order]
    bounds = np.flatnonzero(np.diff(idx_s)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(idx_s)]])
    for a, e in zip(starts, ends):
        k = idx_s[a]
        if solid.flat[k]:
            top.flat[k] = np.percentile(ys[a:e], 80)
    return solid, top, nb


def build_solid_mesh(solid, top, nb, H, i0, j0, cell, min_height=0.3):
    """One box per solid cell, from the ground under it (or the median
    ground level when that cell has no floor) up to the samples' top.
    Returns (quad xyz (4,3), kind, top height, confirmed) with kind in
    stop / ssouth / swest / snorth / seast."""
    finite = H[np.isfinite(H)]
    level = float(np.nanmedian(finite)) if len(finite) else 0.0
    quads = []
    for j, i in zip(*np.nonzero(solid)):
        base = H[j, i] if np.isfinite(H[j, i]) else level
        t = top[j, i] if np.isfinite(top[j, i]) else base + min_height
        t = max(t, base + min_height)
        conf = bool(nb[j, i] >= 2)
        x0, x1 = (i0 + i) * cell, (i0 + i + 1) * cell
        z0, z1 = (j0 + j) * cell, (j0 + j + 1) * cell
        quads.append((np.array([[x0, t, z0], [x1, t, z0], [x1, t, z1], [x0, t, z1]]), "stop", t, conf))
        quads.append((np.array([[x0, base, z0], [x1, base, z0], [x1, t, z0], [x0, t, z0]]), "ssouth", t, conf))
        quads.append((np.array([[x0, base, z0], [x0, base, z1], [x0, t, z1], [x0, t, z0]]), "swest", t, conf))
        quads.append((np.array([[x0, base, z1], [x1, base, z1], [x1, t, z1], [x0, t, z1]]), "snorth", t, conf))
        quads.append((np.array([[x1, base, z0], [x1, base, z1], [x1, t, z1], [x1, t, z0]]), "seast", t, conf))
    return quads


SOLID_SIDE = {"stop": 1.0, "ssouth": 0.72, "snorth": 0.72, "swest": 0.55, "seast": 0.55}
SOLID_VISIBLE = {"sw": ("ssouth", "swest"), "se": ("ssouth", "seast"),
                 "ne": ("snorth", "seast"), "nw": ("snorth", "swest")}


def solid_colour(kind, confirmed):
    base = SOLID_HI if confirmed else SOLID_LO
    return np.clip(base * SOLID_SIDE[kind], 0, 1)


def height_field(pts, cell, min_pts=4, fill=True, smooth=True, min_cluster=6):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    """Grid the floor points: median height per cell, hole filling, 3x3
    median smoothing.  Returns (H, i0, j0) with NaN for empty cells; cell
    (i, j) covers x in [(i0+i)*cell, (i0+i+1)*cell), z likewise."""
    ci = np.floor(pts[:, 0] / cell).astype(np.int64)
    cj = np.floor(pts[:, 2] / cell).astype(np.int64)
    i0, j0 = ci.min(), cj.min()
    W, Hn = int(ci.max() - i0 + 1), int(cj.max() - j0 + 1)
    H = np.full((Hn, W), np.nan)
    idx = (cj - j0) * W + (ci - i0)
    order = np.argsort(idx, kind="stable")
    idx_s, y_s = idx[order], pts[order, 1]
    bounds = np.flatnonzero(np.diff(idx_s)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(idx_s)]])
    for a, e in zip(starts, ends):
        if e - a >= min_pts:
            H.flat[idx_s[a]] = np.median(y_s[a:e])
    if fill:
        # Fill single-cell holes: empty cells with >= 5 of 8 filled neighbours.
        P = np.pad(H, 1, constant_values=np.nan)
        nb = np.stack([P[dr:dr + Hn, dc:dc + W]
                       for dr in (0, 1, 2) for dc in (0, 1, 2) if (dr, dc) != (1, 1)])
        cnt = np.isfinite(nb).sum(0)
        with np.errstate(invalid="ignore"):
            mean_nb = np.nanmean(nb, axis=0)
        holes = np.isnan(H) & (cnt >= 5)
        H[holes] = mean_nb[holes]
    if smooth:
        P = np.pad(H, 1, constant_values=np.nan)
        nb = np.stack([P[dr:dr + Hn, dc:dc + W] for dr in (0, 1, 2) for dc in (0, 1, 2)])
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(nb, axis=0)
        keep = np.isfinite(H)
        H[keep] = med[keep]
    if min_cluster > 1:
        # Drop islands smaller than min_cluster cells (8-connected).
        from scipy import ndimage
        lab, n = ndimage.label(np.isfinite(H), structure=np.ones((3, 3)))
        if n:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            small = np.isin(lab, 1 + np.flatnonzero(sizes < min_cluster))
            H[small] = np.nan
    return H, int(i0), int(j0)


def corner_heights(H):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    """Height at each grid corner = mean of the (up to 4) adjacent cells."""
    Hn, W = H.shape
    P = np.pad(H, 1, constant_values=np.nan)
    stack = np.stack([P[0:Hn + 1, 0:W + 1], P[0:Hn + 1, 1:W + 2],
                      P[1:Hn + 2, 0:W + 1], P[1:Hn + 2, 1:W + 2]])
    with np.errstate(invalid="ignore"):
        return np.nanmean(stack, axis=0)          # (Hn+1, W+1)


def build_mesh(H, i0, j0, cell, base_drop=0.3):
    """Top quads + visible skirts (south and west faces, for a viewer at the
    south-west).  Returns lists of (quad xyz (4,3), kind, elev)."""
    Hn, W = H.shape
    C = corner_heights(H)
    base = np.nanmin(H) - base_drop
    quads = []
    for j in range(Hn):
        for i in range(W):
            h = H[j, i]
            if not np.isfinite(h):
                continue
            x0, x1 = (i0 + i) * cell, (i0 + i + 1) * cell
            z0, z1 = (j0 + j) * cell, (j0 + j + 1) * cell
            c00, c10, c01, c11 = C[j, i], C[j, i + 1], C[j + 1, i], C[j + 1, i + 1]
            quads.append((np.array([[x0, c00, z0], [x1, c10, z0], [x1, c11, z1], [x0, c01, z1]]),
                          "top", h))
            # South face (toward −z): neighbour j-1
            hs = H[j - 1, i] if j > 0 else np.nan
            if not np.isfinite(hs):
                lo0 = lo1 = base
            else:
                lo0, lo1 = C[j - 1 + 1, i], C[j - 1 + 1, i + 1]   # shared edge → no face
                lo0 = lo1 = None
            if lo0 is not None:
                quads.append((np.array([[x0, lo0, z0], [x1, lo1, z0], [x1, c10, z0], [x0, c00, z0]]),
                              "south", h))
            # West face (toward −x): neighbour i-1
            hw = H[j, i - 1] if i > 0 else np.nan
            if not np.isfinite(hw):
                quads.append((np.array([[x0, base, z0], [x0, base, z1], [x0, c01, z1], [x0, c00, z0]]),
                              "west", h))
    return quads, base


def iso_project(xyz, view="sw"):
    """30° isometric: east → right-up, north → left-up, up → up (viewer at
    the south-west).  Other views rotate the world about Y first."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    rot = {"sw": 0, "se": 90, "ne": 180, "nw": 270}[view]
    a = math.radians(rot)
    xr = x * math.cos(a) - z * math.sin(a)
    zr = x * math.sin(a) + z * math.cos(a)
    sx = (xr - zr) * math.cos(math.radians(30))
    sy = (xr + zr) * math.sin(math.radians(30)) + y
    depth = xr + zr                                  # larger = farther
    return sx, sy, depth


def ramp(t):
    t = np.clip(t, 0, 1)[..., None]
    return RAMP_LO * (1 - t) + RAMP_HI * t


def write_ply(path: Path, quads, y_lo, y_hi):
    items = []
    for q, kind, h in quads:
        t = (h - y_lo) / max(y_hi - y_lo, 1e-6)
        items.append((q, ramp(np.array(t)) * {"top": 1.0, "south": 0.7, "west": 0.55}[kind]))
    write_quads_ply(path, items)


def write_solids_ply(path: Path, squads):
    write_quads_ply(path, [(q, solid_colour(kind, conf)) for q, kind, h, conf in squads])


def write_quads_ply(path: Path, items):
    """items = (quad xyz (4,3), rgb in 0..1).  Two triangles per quad plus
    3x3 dense samples so point-cloud viewers show a surface."""
    verts, faces, cols = [], [], []
    for q, rgb in items:
        n0 = len(verts)
        col = (np.asarray(rgb) * 255).astype(int)
        for v in q:
            verts.append(v); cols.append(col)
        faces.append((n0, n0 + 1, n0 + 2)); faces.append((n0, n0 + 2, n0 + 3))
    uv = [(a, b) for a in (0.17, 0.5, 0.83) for b in (0.17, 0.5, 0.83)]
    for q, rgb in items:
        col = (np.asarray(rgb) * 255).astype(int)
        for a, b in uv:
            v = (1 - a) * (1 - b) * q[0] + a * (1 - b) * q[1] + a * b * q[2] + (1 - a) * b * q[3]
            verts.append(v); cols.append(col)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment overslam y_up rgb\n")
        f.write(f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for v, c in zip(verts, cols):
            f.write(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f} {c[0]} {c[1]} {c[2]}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def render(quads, base, H, i0, j0, cell, poses, traj, out_path, view, map_name, report,
           squads=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    finite = H[np.isfinite(H)]
    y_lo, y_hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    if y_hi - y_lo < 0.2:
        mid = 0.5 * (y_lo + y_hi); y_lo, y_hi = mid - 0.1, mid + 0.1
    cmap = LinearSegmentedColormap.from_list("ground", [RAMP_LO, RAMP_HI])
    norm = Normalize(y_lo, y_hi)

    # Lighting for top faces: normal from the quad's two edges, light from
    # the upper-left-front so the slopes read.
    light = np.array([-0.4, 0.8, -0.45]); light /= np.linalg.norm(light)
    polys, facecols, depths = [], [], []
    for q, kind, h in quads:
        sx, sy, d = iso_project(q, view)
        base_col = np.array(cmap(norm(h)))[:3]
        if kind == "top":
            n = np.cross(q[1] - q[0], q[3] - q[0]); n /= (np.linalg.norm(n) + 1e-9)
            if n[1] < 0: n = -n
            shade = 0.72 + 0.28 * max(0.0, float(n @ light))
            col = base_col * shade
        else:
            col = base_col * (0.62 if kind == "south" else 0.46)
        polys.append(np.stack([sx, sy], 1)); facecols.append(np.clip(col, 0, 1))
        # painter's order: far (large depth) first; skirts just before their top
        depths.append(float(d.mean()) + (0.001 if kind == "top" else 0.0))
    # Solid boxes: top plus the two sides that face this viewpoint; drawn
    # after the ground cell they stand on (same depth, higher priority).
    vis = SOLID_VISIBLE[view]
    n_solid_drawn = 0
    for q, kind, h, conf in squads:
        if kind != "stop" and kind not in vis:
            continue
        sx, sy, d = iso_project(q, view)
        polys.append(np.stack([sx, sy], 1)); facecols.append(solid_colour(kind, conf))
        depths.append(float(d.mean()) + (0.003 if kind == "stop" else 0.002))
        n_solid_drawn += kind == "stop"
    order = np.argsort(-np.array(depths), kind="stable")
    polys = [polys[k] for k in order]; facecols = [facecols[k] for k in order]

    all_xy = np.concatenate(polys)
    xmin, xmax = all_xy[:, 0].min(), all_xy[:, 0].max()
    ymin, ymax = all_xy[:, 1].min(), all_xy[:, 1].max()
    span = max(xmax - xmin, ymax - ymin)
    fig_w = 14; fig_h = max(8, fig_w * (ymax - ymin + 0.1 * span) / (xmax - xmin + 0.1 * span))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor(PAGE_BG); ax.set_facecolor(PAGE_BG)
    ax.add_collection(PolyCollection(polys, facecolors=facecols, edgecolors="none",
                                     antialiased=True))

    # Walked path: the floor under each burst camera is CAMERA_H below it,
    # i.e. at the pose's y (the camera-height prior), slightly raised.
    if poses is not None and len(poses) > 1:
        tz = np.stack([poses[:, 0], poses[:, 1] + 0.04, poses[:, 2]], 1)
        sx, sy, _ = iso_project(tz, view)
        ax.plot(sx, sy, "-", color=INK, lw=2, alpha=0.9, zorder=5)
        ax.plot(sx, sy, ".", color=INK, ms=4, alpha=0.9, zorder=5)
        ax.plot(sx[0], sy[0], "s", color="#00ff88", ms=8, mec="white", mew=0.8, zorder=6)
        ax.plot(sx[-1], sy[-1], "o", color="#ff8800", ms=8, mec="white", mew=0.8, zorder=6)
    # Spawn marker
    sx0, sy0, _ = iso_project(np.array([[0.0, float(np.nanmedian(finite)) + 0.04, 0.0]]), view)
    ax.plot(sx0, sy0, "*", color="#00ff88", ms=14, mec="white", mew=0.8, zorder=6)

    # Compass + scale: E and N arrows are exactly 5 m long, up is 1 m.
    # Drawn in a reserved strip below the geometry so it never overlaps it.
    gx, gy = xmin + 0.14 * span, ymin - 0.10 * span
    for vec, lbl in (((5, 0, 0), "E  5 m"), ((0, 0, 5), "N  5 m"), ((0, 1, 0), "up 1 m")):
        ex, ey, _ = iso_project(np.array([[0, 0, 0], vec], float), view)
        ax.annotate("", xy=(gx + ex[1] - ex[0], gy + ey[1] - ey[0]), xytext=(gx, gy),
                    arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.4), zorder=7)
        ax.text(gx + 1.12 * (ex[1] - ex[0]), gy + 1.12 * (ey[1] - ey[0]), lbl,
                color=INK_2, fontsize=8, ha="center", va="center", zorder=7)

    ax.set_xlim(xmin - 0.05 * span, xmax + 0.05 * span)
    ax.set_ylim(ymin - 0.16 * span, ymax + 0.05 * span)
    ax.set_aspect("equal"); ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, shrink=0.5)
    cbar.set_label("ground elevation above spawn floor (m)", color=INK, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=INK_2)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=INK_2, fontsize=8)
    cbar.outline.set_edgecolor("#444")

    n_cells = int(np.isfinite(H).sum()); area = n_cells * cell * cell
    n_fit = sum(1 for r in report if r[2] != 1.0)
    solid_txt = f"  ·  {n_solid_drawn} solid cells" if n_solid_drawn else ""
    ax.set_title(f"{map_name}  ·  ground surface from the floor fit  ·  {area:.0f} m² in "
                 f"{cell*100:.0f} cm cells  ·  {len(report)} bursts, {n_fit} scale-corrected"
                 f"{solid_txt}  ·  view from {view.upper()}",
                 color=INK, fontsize=10, pad=8)
    legend = [Line2D([0], [0], color=INK, lw=2, label="walked path"),
              Line2D([0], [0], marker="s", color="none", markerfacecolor="#00ff88", ms=7, label="start"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor="#ff8800", ms=7, label="end"),
              Line2D([0], [0], marker="*", color="none", markerfacecolor="#00ff88", ms=10, label="spawn origin")]
    if n_solid_drawn:
        legend += [Line2D([0], [0], marker="s", color="none", markerfacecolor=SOLID_HI, ms=8,
                          label="solid, seen from 2+ bursts"),
                   Line2D([0], [0], marker="s", color="none", markerfacecolor=SOLID_LO, ms=8,
                          label="solid, one burst")]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"saved → {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="kingsrow2")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--cell", type=float, default=0.25, help="grid cell size in metres")
    ap.add_argument("--min-pts", type=int, default=4, help="floor points needed per cell")
    ap.add_argument("--cam-h", type=float, default=CAMERA_H)
    ap.add_argument("--no-scale-fix", action="store_true",
                    help="do not rescale bursts by CAMERA_H / fitted camera height")
    ap.add_argument("--level", action="store_true",
                    help="shift every burst's floor to the common median height "
                         "(treat the area as flat; removes vertical-tracker drift)")
    ap.add_argument("--no-fill", action="store_true"); ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--min-cluster", type=int, default=6,
                    help="drop ground islands smaller than this many cells")
    ap.add_argument("--view", choices=["sw", "se", "ne", "nw"], default="sw",
                    help="corner the viewer stands at")
    ap.add_argument("--out", default=None, help="PNG path (default maps/<map>/ground_iso.png)")
    ap.add_argument("--no-solids", action="store_true", help="leave out the solid-object layer")
    ap.add_argument("--solid-min-hits", type=int, default=10,
                    help="samples a cell needs (with --solid-min-bursts agreeing) to be solid")
    ap.add_argument("--solid-min-bursts", type=int, default=2,
                    help="bursts that must each put 5+ samples in the cell")
    ap.add_argument("--solid-strong", type=int, default=60,
                    help="samples from a single burst that make a cell solid on their own")
    ap.add_argument("--solid-clear", type=float, default=0.5,
                    help="radius (m) around the walked path kept free of solids")
    args = ap.parse_args()

    md = Path(args.maps_dir) / args.map
    floor, off, poses, stats, traj, solid, soff = load_map(md)
    if len(floor) == 0:
        raise SystemExit("floor_clouds.npy is empty — no floor fit in this capture")
    pts, report, xform = correct_bursts(floor, off, poses, stats, args.cam_h,
                                        scale_fix=not args.no_scale_fix, level=args.level)
    print(f"{len(pts):,} floor points in {len(report)} bursts")
    print(" burst  n_pts  cam→floor  fit c  scale  floor y")
    for b, n, s, med, c_med, c_f in report:
        print(f"  {b:4d} {n:6d}    {c_med:5.2f}   {('%5.2f' % c_f) if c_f else '   --'}  {s:5.2f}  {med:+.2f}")
    H, i0, j0 = height_field(pts, args.cell, args.min_pts,
                             fill=not args.no_fill, smooth=not args.no_smooth,
                             min_cluster=args.min_cluster)
    finite = H[np.isfinite(H)]
    print(f"height field: {H.shape[1]}x{H.shape[0]} cells, {len(finite):,} filled "
          f"({len(finite)*args.cell**2:.0f} m²), elevation {finite.min():+.2f}..{finite.max():+.2f} m")
    squads = []
    if solid is not None and len(solid) and not args.no_solids:
        spts = apply_xform(solid, soff, poses, xform, args.cam_h)
        H, i0, j0 = pad_grid(H, i0, j0, spts, args.cell)
        smask, stop, nb = solid_cells(spts, soff, H, i0, j0, args.cell, args.solid_min_hits,
                                      args.solid_min_bursts, args.solid_strong,
                                      poses=poses, clear_r=args.solid_clear)
        squads = build_solid_mesh(smask, stop, nb, H, i0, j0, args.cell)
        n_conf = int((smask & (nb >= 2)).sum())
        print(f"solids: {len(spts):,} standing samples → {int(smask.sum())} solid cells "
              f"({n_conf} seen from 2+ bursts), top height "
              f"{np.nanmin(stop[smask]) - np.nanmedian(finite):+.1f}..{np.nanmax(stop[smask]) - np.nanmedian(finite):+.1f} m above the ground")
        write_solids_ply(md / "solids.ply", squads)
    elif solid is None:
        print("solids: no solid_clouds.npy (capture with the current cartographer or run fit_solids.py)")
    quads, base = build_mesh(H, i0, j0, args.cell)
    y_lo, y_hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    write_ply(md / "ground.ply", quads, y_lo, y_hi)
    print(f"mesh: {len(quads):,} quads → {md / 'ground.ply'}"
          + (f" + {md / 'solids.ply'}" if squads else "")
          + f"  (view with: python view-ply.py {md / 'ground.ply'})")
    out = args.out or str(md / "ground_iso.png")
    render(quads, base, H, i0, j0, args.cell, poses, traj, out, args.view, args.map, report,
           squads=squads)


if __name__ == "__main__":
    main()
