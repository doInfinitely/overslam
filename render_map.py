#!/usr/bin/env python3
"""Top-down floorplan from Mei Cartographer voxel map.

Usage:
    python render_map.py --map kingsrow [--maps-dir maps] [--out floorplan.png]
    python render_map.py --map kingsrow --xlim -40 40 --zlim -40 40  # zoom to spawn

Colours (map with a floor fit — floor_clouds.npy present):
    dark background  — unmapped / void
    plasma gradient  — confirmed floor (v-disparity inliers), by elevation
    white            — other geometry (walls, props, ledges)
    cyan line        — trajectory, green square = start, orange dot = end

Colours (legacy map without floor_clouds.npy):
    plasma gradient  — lowest observed point per cell, by elevation

World frame: X east, Y up, Z north, spawn floor at y = 0.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

CELL      = 0.05
BG_COLOUR = np.array([0.10, 0.10, 0.12, 1.0])


def load_cloud(map_dir: Path):
    cloud = np.load(map_dir / "cloud.npy")
    cov_path = map_dir / "coverage.json"
    meta = json.loads(cov_path.read_text()) if cov_path.exists() else {}
    traj_path = map_dir / "trajectory.npy"
    traj = np.load(traj_path) if traj_path.exists() else None
    floor_path = map_dir / "floor_clouds.npy"
    floor = np.load(floor_path) if floor_path.exists() else None
    if floor is not None and len(floor) == 0:
        floor = None
    return cloud, meta, traj, floor


PLAYER_H = 1.8   # minimum vertical clearance (metres) to be traversable


def build_grid(cloud: np.ndarray):
    """Build floor height map + per-cell clearance from the voxel column.

    Returns (hmap, clearance) where both are dicts keyed by (i, j):
      hmap[(i,j)]       : floor Y (min voxel Y in cell)
      clearance[(i,j)]  : largest gap in the Y column above the floor,
                          within a 4 m search window.  Three regimes:
                            >= PLAYER_H  → traversable (open floor or door)
                            [0, PLAYER_H) → blocked (box, low ceiling, wall)
                          Cells with voxels only below OR only above camera
                          median are marked as clearance=inf (unconfirmed).
    """
    y_all = cloud[:, 1]
    y_med = float(np.median(y_all))
    y_lo  = float(np.percentile(y_all, 5))
    y_hi  = float(np.percentile(y_all, 95))
    y_span = max(y_hi - y_lo, 1.0)
    y_keep = (y_all >= y_med - y_span * 1.5) & (y_all <= y_med + y_span * 1.5)
    cloud = cloud[y_keep]

    ci = np.floor(cloud[:, 0] / CELL).astype(np.int32)
    cj = np.floor(cloud[:, 2] / CELL).astype(np.int32)
    y  = cloud[:, 1]

    by_cell: dict = defaultdict(list)
    for i, j, yv in zip(ci, cj, y):
        by_cell[(i, j)].append(yv)

    hmap      = {}
    clearance = {}
    for (i, j), ys in by_cell.items():
        arr      = np.sort(np.asarray(ys, dtype=np.float32))
        floor_y  = float(arr.min())
        hmap[(i, j)] = floor_y

        # Largest gap in Y within [floor_y, floor_y + 4m].
        # Require at least one voxel below AND one above y_med so we're not
        # fooled by a cell that only has floor voxels (unknown overhead).
        has_below = bool((arr < y_med).any())
        has_above = bool((arr > y_med).any())
        if not (has_below and has_above):
            clearance[(i, j)] = float('inf')   # unconfirmed — treat as open
            continue

        window = arr[(arr >= floor_y) & (arr <= floor_y + 4.0)]
        if len(window) < 2:
            clearance[(i, j)] = float('inf')
        else:
            clearance[(i, j)] = float(np.diff(window).max())

    # Density filter — drop isolated cells.
    MIN_NEIGHBORS = 2
    all_cells = set(hmap.keys())
    keep = {k for k in hmap
            if sum(1 for di in (-1,0,1) for dj in (-1,0,1)
                   if (di or dj) and (k[0]+di, k[1]+dj) in all_cells)
               >= MIN_NEIGHBORS}
    hmap      = {k: v for k, v in hmap.items()      if k in keep}
    clearance = {k: v for k, v in clearance.items() if k in keep}

    # Spatial crop.
    if hmap:
        xs = np.array([k[0] for k in hmap])
        zs = np.array([k[1] for k in hmap])
        x_lo, x_hi = np.percentile(xs, 10), np.percentile(xs, 90)
        z_lo, z_hi = np.percentile(zs, 10), np.percentile(zs, 90)
        xc = (x_lo + x_hi) / 2; xr = (x_hi - x_lo) * 0.75
        zc = (z_lo + z_hi) / 2; zr = (z_hi - z_lo) * 0.75
        keep2 = {k for k in hmap
                 if abs(k[0] - xc) <= xr and abs(k[1] - zc) <= zr}
        hmap      = {k: v for k, v in hmap.items()      if k in keep2}
        clearance = {k: v for k, v in clearance.items() if k in keep2}

    return hmap, clearance


WALL_COLOUR = np.array([0.92, 0.92, 0.95, 1.0])


def floor_cells_from_cloud(floor: np.ndarray) -> dict:
    """(i, j) → median floor Y over the floor-fit inlier points."""
    fi = np.floor(floor[:, 0] / CELL).astype(np.int32)
    fj = np.floor(floor[:, 2] / CELL).astype(np.int32)
    acc: dict = defaultdict(list)
    for i, j, y in zip(fi, fj, floor[:, 1]):
        acc[(int(i), int(j))].append(float(y))
    return {k: float(np.median(v)) for k, v in acc.items()}


def render(hmap, clearance, meta, traj, out_path, xlim=None, zlim=None,
           floor=None, map_name="map"):
    def in_bounds(i, j):
        x, z = i * CELL, j * CELL
        if xlim and not (xlim[0] <= x <= xlim[1]): return False
        if zlim and not (zlim[0] <= z <= zlim[1]): return False
        return True

    cells = {k: v for k, v in hmap.items() if in_bounds(*k)}
    fcells = ({k: v for k, v in floor_cells_from_cloud(floor).items()
               if in_bounds(*k)} if floor is not None else {})
    if not cells and not fcells:
        print("No cells in the requested region.")
        return

    all_keys = list(cells) + list(fcells)
    min_i = min(k[0] for k in all_keys); max_i = max(k[0] for k in all_keys)
    min_j = min(k[1] for k in all_keys); max_j = max(k[1] for k in all_keys)
    W = max_i - min_i + 1
    H = max_j - min_j + 1
    print(f"grid {W}×{H} cells  ({W*CELL:.0f}×{H*CELL:.0f} m)  {len(cells):,} filled")

    ys = list(fcells.values()) if fcells else list(cells.values())
    y_lo = float(np.percentile(ys, 2))
    y_hi = float(np.percentile(ys, 98))
    if y_hi - y_lo < 0.5: y_hi = y_lo + 1.0

    try:
        cmap = plt.colormaps["plasma"]
    except (AttributeError, TypeError):
        cmap = cm.get_cmap("plasma")
    norm = Normalize(vmin=y_lo, vmax=y_hi)

    img = np.tile(BG_COLOUR, (H, W, 1))
    if cells:
        cell_keys = np.array(list(cells.keys()), dtype=np.int32)    # (N, 2)
        cell_ys   = np.array(list(cells.values()), dtype=np.float32)
        rows_idx  = cell_keys[:, 1] - min_j
        cols_idx  = cell_keys[:, 0] - min_i
        if fcells:
            # Floor-fit map: geometry cells are walls/props (white) and the
            # confirmed floor is painted over them by elevation.
            img[rows_idx, cols_idx] = WALL_COLOUR
        else:
            img[rows_idx, cols_idx] = cmap(norm(cell_ys))
    if fcells:
        f_keys = np.array(list(fcells.keys()), dtype=np.int32)
        f_ys   = np.array(list(fcells.values()), dtype=np.float32)
        img[f_keys[:, 1] - min_j, f_keys[:, 0] - min_i] = cmap(norm(f_ys))

    aspect = W / H
    fig_h  = 14
    fig_w  = max(10, fig_h * aspect + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#181820")
    ax.set_facecolor("#181820")

    # Always expand view to include origin (spawn).
    x0 = min(min_i * CELL, 0.0)
    x1 = max((max_i + 1) * CELL, 0.0)
    z0 = min(min_j * CELL, 0.0)
    z1 = max((max_j + 1) * CELL, 0.0)
    extent = [min_i * CELL, (max_i + 1) * CELL,
              min_j * CELL, (max_j + 1) * CELL]
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    ax.set_xlim(x0 - 1, x1 + 1)
    ax.set_ylim(z0 - 1, z1 + 1)

    # Trajectory path
    if traj is not None and len(traj) > 1:
        ax.plot(traj[:, 0], traj[:, 1], "-", color="#00aaff",
                linewidth=1.2, alpha=0.7, zorder=19, label="path")
        step = max(1, len(traj) // 80)
        ax.plot(traj[::step, 0], traj[::step, 1], ".",
                color="#00aaff", markersize=2, alpha=0.5, zorder=19)
        # Mark start and end
        ax.plot(traj[0, 0], traj[0, 1], "s", color="#00ff88", markersize=7,
                markeredgecolor="white", markeredgewidth=0.8, zorder=22)
        ax.plot(traj[-1, 0], traj[-1, 1], "o", color="#ff8800", markersize=7,
                markeredgecolor="white", markeredgewidth=0.8, zorder=22)

    # Bot pose arrow (from coverage.json if available, else last trajectory point)
    pose = meta.get("pose", {})
    t_pos = pose.get("t", None)
    yaw   = pose.get("yaw", 0.0)
    if t_pos is None and traj is not None and len(traj) > 0:
        t_pos = [traj[-1, 0], 0, traj[-1, 1]]
    if t_pos is not None:
        bx, bz = float(t_pos[0]), float(t_pos[2])
        arrow_len = max(W, H) * CELL * 0.025
        ax.annotate("",
                    xy=(bx + np.sin(yaw)*arrow_len, bz + np.cos(yaw)*arrow_len),
                    xytext=(bx, bz),
                    arrowprops=dict(arrowstyle="->", color="#00ff88", lw=1.5),
                    zorder=21)

    # Colourbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("elevation (m)", color="white", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Scale bar
    sb_len = 10.0
    sb_x0  = extent[0] + (extent[1]-extent[0])*0.04
    sb_z0  = extent[2] + (extent[3]-extent[2])*0.03
    ax.plot([sb_x0, sb_x0+sb_len], [sb_z0, sb_z0], "-", color="white", lw=2, zorder=15)
    ax.text(sb_x0+sb_len/2, sb_z0+(extent[3]-extent[2])*0.01,
            "10 m", color="white", ha="center", va="bottom", fontsize=9)

    # Spawn marker
    ax.plot(0, 0, "*", color="#00ff88", markersize=14,
            markeredgecolor="white", markeredgewidth=0.8, zorder=25)
    ax.text(0, 0, "  spawn", color="#00ff88", fontsize=9,
            va="bottom", zorder=25)

    # Compass rose (top-right corner of data area)
    cr_x = x1 - (x1 - x0) * 0.06
    cr_z = z1 - (z1 - z0) * 0.06
    asz  = max(x1 - x0, z1 - z0) * 0.04
    ax.annotate("", xy=(cr_x, cr_z + asz), xytext=(cr_x, cr_z),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5), zorder=25)
    ax.text(cr_x, cr_z + asz * 1.3, "N", color="white",
            ha="center", va="bottom", fontsize=10, fontweight="bold", zorder=25)
    ax.annotate("", xy=(cr_x + asz, cr_z), xytext=(cr_x, cr_z),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.5), zorder=25)
    ax.text(cr_x + asz * 1.3, cr_z, "E", color="white",
            ha="left", va="center", fontsize=10, fontweight="bold", zorder=25)

    ax.set_xlabel("X  (east →, m)", color="white", fontsize=10)
    ax.set_ylabel("Z  (north ↑, m)", color="white", fontsize=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#444")

    floor_txt = (f"{len(fcells):,} floor cells (white = walls/props)" if fcells
                 else "no floor fit — colour = lowest point per cell")
    ax.set_title(
        f"{map_name}  ·  {len(cells):,} geometry cells  ·  {floor_txt}  ·  "
        f"elev {y_lo:.1f}–{y_hi:.1f} m",
        color="white", fontsize=10, pad=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"saved → {out_path}")
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map",      default="kingsrow")
    ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--out",      default=None,
                    help="output PNG path (default: maps/<map>/floorplan.png)")
    ap.add_argument("--xlim",     nargs=2, type=float, default=None,
                    metavar=("XMIN", "XMAX"),
                    help="world-X crop window in metres")
    ap.add_argument("--zlim",     nargs=2, type=float, default=None,
                    metavar=("ZMIN", "ZMAX"),
                    help="world-Z crop window in metres")
    args = ap.parse_args()

    map_dir  = Path(args.maps_dir) / args.map
    out_path = args.out or str(map_dir / "floorplan.png")

    cloud, meta, traj, floor = load_cloud(map_dir)
    print(f"loaded {len(cloud):,} voxels from {map_dir}")
    if traj is not None:
        print(f"trajectory: {len(traj)} poses")
    if floor is not None:
        print(f"floor fit: {len(floor):,} floor points")
    else:
        print("no floor_clouds.npy — run fit_floor.py (new captures only)")
    hmap, clearance = build_grid(cloud)
    print(f"cells after density filter: {len(hmap):,}")
    n_open    = sum(1 for v in clearance.values() if v >= PLAYER_H)
    n_blocked = sum(1 for v in clearance.values() if v != float('inf') and v < PLAYER_H)
    print(f"  traversable: {n_open:,}  blocked: {n_blocked:,}")
    render(hmap, clearance, meta, traj, out_path, xlim=args.xlim, zlim=args.zlim,
           floor=floor, map_name=args.map)


if __name__ == "__main__":
    main()
