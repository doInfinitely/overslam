#!/usr/bin/env python3
"""Rectify a level by sweeping quantised planes through it (the user's scheme, 2026-12-22).

Orientations: a plane rotated about the x, y and z axes, --rot steps of 180/rot degrees about each (about y that is
walls at every heading; about x and z it is floors, slopes and the walls facing z and x), duplicates dropped.  Each
oriented plane is swept along its normal in steps of --step and carries a grid of --cell squares; a square stays
when at least --min-pts surface points lie within --thr of the plane over it.  No competition between planes: every
plane keeps every square it earns.  Then the islands, the connected patches of squares on one plane, are compared:
an island that crosses (shares surface points with) a bigger island whose orientation is within --suppress steps of
rotation of its own is dropped.  A surface astride two slabs of one plane is kept once, in the heavier slab.

Input: a splat_mesh .ply (its vertices, already pooled on a grid, with colours), or --positions for the vertices
moved by mesh_evolve / mesh_fuse.  Output: a quad mesh .ply of the kept squares (two triangles each, colour = mean of
the points), x mirrored like the input so mesh_fly opens it, and the capture's cams.json copied beside it.

  python3 mesh_sweep.py <mesh.ply> --rot 16 --thr 0.08 --cell 0.3 --suppress 2 --out <out.ply>
"""
from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_fly import read_ply

B = 1 << 20; Hh = B // 2        # cell key: slab, iu, iv packed in base 2^20


def orientations(rot):
    ns = []
    for k in range(rot):
        th = math.pi * k / rot; c, s = math.cos(th), math.sin(th)
        ns += [(0.0, c, s), (c, 0.0, s), (c, s, 0.0)]
    N = np.array(ns); N[N[:, 0] < -1e-9] *= -1; N[(np.abs(N[:, 0]) < 1e-9) & (N[:, 1] < -1e-9)] *= -1; N[(np.abs(N[:, 0]) < 1e-9) & (np.abs(N[:, 1]) < 1e-9) & (N[:, 2] < 0)] *= -1
    return np.unique(np.round(N, 6), axis=0)


def basis(n):
    a = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, a); u /= np.linalg.norm(u); v = np.cross(n, u); return u, v


def lookup(sorted_keys, q):
    j = np.minimum(np.searchsorted(sorted_keys, q), len(sorted_keys) - 1); return np.where(sorted_keys[j] == q, j, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("--out", default=None); ap.add_argument("--positions", default=None, help="step_NNNN.npy of mesh_evolve / mesh_fuse: these vertex positions instead of the file's")
    ap.add_argument("--rot", type=int, default=16, help="rotations per axis"); ap.add_argument("--thr", type=float, default=0.08, help="a square keeps when points lie within this of the plane (m)")
    ap.add_argument("--cell", type=float, default=0.3, help="grid square size on the plane (m)"); ap.add_argument("--step", type=float, default=None, help="sweep step along the normal (default 2 x thr)")
    ap.add_argument("--min-pts", type=int, default=3, help="points a square needs")
    ap.add_argument("--suppress", type=int, default=2, help="an island crossing a bigger island within this many rotation steps is dropped (0: keep everything)")
    ap.add_argument("--min-island", type=int, default=1, help="islands smaller than this many squares are dropped")
    ap.add_argument("--min-width", type=float, default=2.0, help="an island must average at least this many squares across (squares / longest extent); a one-square strip is a plane slicing a surface, not a surface")
    a = ap.parse_args(); step = a.step or 2 * a.thr; t0 = time.time()
    P, C, _ = read_ply(a.ply); P = P.astype(np.float64); npts = len(P)
    if a.positions:
        P = np.load(a.positions).astype(np.float64); assert len(P) == npts
    N = orientations(a.rot); no = len(N); print(f"{npts:,} points, {no} orientations, step {step:.3f} m, cells {a.cell} m, suppression window {a.suppress} steps ({a.suppress * 180 / a.rot:.1f} deg)", flush=True)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # ---- every plane's squares, and the island of each point on each plane
    sq_keys = []; sq_o = []; sq_island = []; sq_cnt = []; isl_size_all = []; pt_island = np.full((no, npts), -1, np.int64); pt_square = np.full((no, npts), -1, np.int64)
    n_isl = 0; n_sq = 0; width_all = []
    for o, n in enumerate(N):
        u, v = basis(n); pn = P @ n; pu = P @ u; pv = P @ v
        k = np.round(pn / step).astype(np.int64); iu = np.floor(pu / a.cell).astype(np.int64); iv = np.floor(pv / a.cell).astype(np.int64)
        key = ((k + Hh) * B + (iu + Hh)) * B + (iv + Hh)
        # a surface astride two slabs: the lighter slab's points join the heavier one in the same cell column
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        up = uk + B * B; j = lookup(uk, up); has_up = j >= 0                                         # the slab above each square
        lighter_up = has_up & (cnt[np.maximum(j, 0)] > cnt)                                        # move my points up when the slab above is heavier
        lighter_dn = np.zeros(len(uk), bool); dn = lookup(uk, uk - B * B); has_dn = dn >= 0; lighter_dn = has_dn & (cnt[np.maximum(dn, 0)] >= cnt) & ~lighter_up
        shift = np.where(lighter_up, B * B, np.where(lighter_dn, -(B * B), 0)); key = key + shift[inv]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        keep = cnt >= a.min_pts; kk = uk[keep]; kc = cnt[keep]
        # islands: 4-connected squares within one slab
        right = lookup(kk, kk + B); upv = lookup(kk, kk + 1); src = np.concatenate([np.flatnonzero(right >= 0), np.flatnonzero(upv >= 0)]); dst = np.concatenate([right[right >= 0], upv[upv >= 0]])
        g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(kk), len(kk))); nc, lab = connected_components(g, directed=False)
        size = np.bincount(lab, minlength=nc)
        # the island's extent along its two grid axes (in squares), for the width test
        iu_k = (kk % (B * B)) // B; iv_k = kk % B
        ext_u = np.zeros(nc, np.int64); ext_v = np.zeros(nc, np.int64)
        np.maximum.at(ext_u, lab, iu_k); mn = np.full(nc, np.iinfo(np.int64).max); np.minimum.at(mn, lab, iu_k); ext_u = ext_u - mn + 1
        np.maximum.at(ext_v, lab, iv_k); mn = np.full(nc, np.iinfo(np.int64).max); np.minimum.at(mn, lab, iv_k); ext_v = ext_v - mn + 1
        width_all.append(size / np.maximum(ext_u, ext_v))
        sq_of_pt = lookup(kk, key); valid = sq_of_pt >= 0
        pt_square[o, valid] = sq_of_pt[valid] + n_sq; pt_island[o, valid] = lab[sq_of_pt[valid]] + n_isl
        sq_keys.append(kk); sq_o.append(np.full(len(kk), o)); sq_island.append(lab + n_isl); sq_cnt.append(kc); isl_size_all.append(size)
        n_isl += nc; n_sq += len(kk)
    sq_keys = np.concatenate(sq_keys); sq_o = np.concatenate(sq_o); sq_island = np.concatenate(sq_island); sq_cnt = np.concatenate(sq_cnt); isl_size = np.concatenate(isl_size_all); isl_width = np.concatenate(width_all)
    print(f"{n_sq:,} squares in {n_isl:,} islands across {no} planes; {time.time() - t0:.0f}s", flush=True)
    # ---- suppression: an island crossing a bigger island whose orientation is within the window
    suppressed = np.zeros(n_isl, bool)
    if a.suppress > 0:
        cos_win = math.cos(math.radians(a.suppress * 180.0 / a.rot + 0.5)); pairs = 0
        for oa in range(no):
            ia = pt_island[oa]; va = ia >= 0; sa = np.where(va, isl_size[np.maximum(ia, 0)], 0)
            for ob in range(no):
                if ob == oa or abs(float(N[oa] @ N[ob])) < cos_win:
                    continue
                ib = pt_island[ob]; vb = ib >= 0; sb = np.where(vb, isl_size[np.maximum(ib, 0)], 0)
                lose = va & vb & (sb > sa); pairs += 1
                if lose.any():
                    suppressed[np.unique(ia[lose])] = True
        print(f"{pairs} orientation pairs within the window; {suppressed.sum():,} islands suppressed", flush=True)
    small = isl_size < a.min_island; thin = isl_width < a.min_width; print(f"{small.sum():,} islands too small, {(thin & ~small).sum():,} too thin (strips)", flush=True); suppressed |= small | thin
    keep_sq = ~suppressed[sq_island]
    # ---- colours: mean of the points of each kept square (a point colours every plane's square it lies in)
    col = np.zeros((n_sq, 3)); wsum = np.zeros(n_sq)
    for o in range(no):
        s_ = pt_square[o]; v_ = s_ >= 0; np.add.at(col, s_[v_], C[v_]); np.add.at(wsum, s_[v_], 1)
    col = col / np.maximum(wsum, 1)[:, None]
    kk = sq_keys[keep_sq]; o = sq_o[keep_sq]; col = col[keep_sq]
    slab = kk // (B * B) - Hh; rest = kk % (B * B); iu = rest // B - Hh; iv = rest % B - Hh
    U = np.zeros((no, 3)); W_ = np.zeros((no, 3))
    for i, n in enumerate(N):
        U[i], W_[i] = basis(n)
    n_ = N[o]; u_ = U[o]; w_ = W_[o]; base = n_ * (slab * step)[:, None]; V = np.zeros((len(kk), 4, 3))
    for j, (du, dv) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        V[:, j] = base + u_ * ((iu + du) * a.cell)[:, None] + w_ * ((iv + dv) * a.cell)[:, None]
    nq = len(V); verts = V.reshape(-1, 3).astype(np.float32); cols = (np.repeat(col, 4, axis=0).clip(0, 1) * 255).astype(np.uint8)
    idx = np.arange(nq) * 4; tris = np.concatenate([np.stack([idx, idx + 1, idx + 2], 1), np.stack([idx, idx + 2, idx + 3], 1)]).astype(np.int32)
    out = Path(a.out or (a.ply[:-4] + f"_rect_r{a.rot}_t{a.thr:.2f}_c{a.cell:.2f}_s{a.suppress}{'_evolved' if a.positions else ''}.ply"))
    hdr = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
           + f"element face {len(tris)}\nproperty list uchar int vertex_indices\nend_header\n")
    vert = np.zeros(len(verts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]); vert["x"], vert["y"], vert["z"] = verts.T; vert["r"], vert["g"], vert["b"] = cols.T
    face = np.zeros(len(tris), dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")]); face["n"] = 3; face["a"], face["b"], face["c"] = tris.T
    with open(out, "wb") as fh:
        fh.write(hdr.encode()); fh.write(vert.tobytes()); fh.write(face.tobytes())
    cj = Path(a.ply[:-4] + ".cams.json")
    if cj.exists():
        shutil.copy(cj, str(out)[:-4] + ".cams.json")
    per_o = np.bincount(o, minlength=no); top = np.argsort(-per_o)[:4]
    print(f"{nq:,} squares kept ({len(tris):,} triangles) -> {out} ({out.stat().st_size / 1e6:.0f} MB); busiest planes: " + ", ".join(f"({N[i][0]:+.2f},{N[i][1]:+.2f},{N[i][2]:+.2f}) {per_o[i]:,}" for i in top) + f"; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
