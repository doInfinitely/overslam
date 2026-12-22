#!/usr/bin/env python3
"""Polygon fusion on a mesh (the user's scheme, 2026-12-22): every triangle starts as a polygon with its own plane.
In each iteration, every edge shared by two polygons whose normals agree (|n1 . n2| >= threshold) fuses them, and
fusions chain, so a polygon may join one, two or three neighbours that are joining theirs; each connected group
becomes one polygon whose plane goes through the group's area-weighted centroid with the area-weighted average of
the members' normals (signs aligned to the largest member).  The vertices of the group are projected onto that plane;
a vertex shared by several polygons takes the area-weighted mean of its projections.  Repeat until no edge fuses.

Writes <out>/step_NNNN.npy (positions, float16), lab_NNNN.npy (one polygon label per vertex, int32) and meta.json;
mesh_fly.py --fuse <threshold> runs this in the background and scrubs the iterations.

  python3 mesh_fuse.py <mesh.ply> --thr 0.95 --out <dir> --iters 20
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def tri_planes(X, T):
    a = X[T[:, 0]]; cr = np.cross(X[T[:, 1]] - a, X[T[:, 2]] - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(2 * area, 1e-12)[:, None]; c = (a + X[T[:, 1]] + X[T[:, 2]]) / 3.0
    return n.astype(np.float32), c.astype(np.float32), area.astype(np.float32)


def edge_pairs(T):
    """Pairs of triangles sharing an edge (consecutive members of each edge's group; connectivity is what matters)."""
    nf = len(T); nv = int(T.max()) + 1
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64); E.sort(axis=1)
    key = E[:, 0] * nv + E[:, 1]; tri = np.tile(np.arange(nf, dtype=np.int64), 3)
    order = np.argsort(key, kind="stable"); key = key[order]; tri = tri[order]
    same = key[1:] == key[:-1]
    return np.stack([tri[:-1][same], tri[1:][same]], 1)


def run(P, T, thr, out, iters=20, log=print, min_gain=0.001):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    out = Path(out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    X = P.astype(np.float32).copy(); T = T.astype(np.int64); nf = len(T); nv = len(X)
    pairs = edge_pairs(T); log(f"{nv:,} vertices, {nf:,} triangles, {len(pairs):,} edge adjacencies; {time.time() - t0:.0f}s")
    lab = np.arange(nf, dtype=np.int64)                                   # polygon of each triangle
    n_t, c_t, a_t = tri_planes(X, T)
    pn, pc, pa = n_t.copy(), c_t.copy(), a_t.copy()                       # polygon planes (indexed by label)
    np.save(out / "step_0000.npy", X.astype(np.float16)); vl = np.zeros(nv, np.int64); vl[T[:, 0]] = lab; vl[T[:, 1]] = lab; vl[T[:, 2]] = lab; np.save(out / "lab_0000.npy", vl.astype(np.int32))
    json.dump(dict(thr=thr, iters=iters, triangles=int(nf), vertices=int(nv), polygons=[int(nf)]), open(out / "meta.json", "w"))
    counts = [int(nf)]
    for it in range(1, iters + 1):
        # which polygon pairs fuse: adjacent polygons whose normals agree
        l1 = lab[pairs[:, 0]]; l2 = lab[pairs[:, 1]]; diff = l1 != l2
        dot = np.abs((pn[l1[diff]] * pn[l2[diff]]).sum(1)); ok = dot >= thr
        f1 = l1[diff][ok]; f2 = l2[diff][ok]
        n_poly = int(lab.max()) + 1
        g = coo_matrix((np.ones(len(f1), np.float32), (f1, f2)), shape=(n_poly, n_poly)); ncomp, comp = connected_components(g, directed=False)
        new_lab = comp[lab]                                                 # every triangle's new polygon
        _, new_lab = np.unique(new_lab, return_inverse=True); n_new = int(new_lab.max()) + 1
        # the new planes: area-weighted centroid; area-weighted normal with signs aligned to the largest member
        n_t, c_t, a_t = tri_planes(X, T)
        A = np.bincount(new_lab, weights=a_t, minlength=n_new).astype(np.float32)
        C = np.stack([np.bincount(new_lab, weights=a_t * c_t[:, k], minlength=n_new) for k in range(3)], 1) / np.maximum(A, 1e-12)[:, None]
        big = np.zeros(n_new, np.int64); order = np.argsort(a_t); big[new_lab[order]] = order                  # the largest-area triangle of each polygon lands last
        ref = n_t[big][new_lab]; sgn = np.where((n_t * ref).sum(1) < 0, -1.0, 1.0).astype(np.float32)
        N = np.stack([np.bincount(new_lab, weights=a_t * sgn * n_t[:, k], minlength=n_new) for k in range(3)], 1); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
        # project: every triangle corner onto its polygon's plane, averaged per vertex with the triangle's area
        Xn = np.zeros_like(X); Wn = np.zeros(nv, np.float32)
        for k in range(3):
            v = T[:, k]; p = X[v]; nrm = N[new_lab]; d = ((p - C[new_lab]) * nrm).sum(1); proj = p - d[:, None] * nrm
            np.add.at(Xn, v, proj * a_t[:, None]); np.add.at(Wn, v, a_t)
        X = np.where(Wn[:, None] > 0, Xn / np.maximum(Wn, 1e-12)[:, None], X).astype(np.float32)
        lab = new_lab.astype(np.int64); pn, pc, pa = N.astype(np.float32), C.astype(np.float32), A
        vl = np.zeros(nv, np.int64); vl[T[:, 0]] = lab; vl[T[:, 1]] = lab; vl[T[:, 2]] = lab
        np.save(out / f"step_{it:04d}.npy", X.astype(np.float16)); np.save(out / f"lab_{it:04d}.npy", vl.astype(np.int32)); counts.append(n_new)
        json.dump(dict(thr=thr, iters=iters, triangles=int(nf), vertices=int(nv), polygons=counts), open(out / "meta.json", "w"))
        gain = 1 - n_new / counts[-2]
        log(f"  iteration {it}: {len(f1):,} fusing edges -> {n_new:,} polygons ({100 * gain:.1f}% fewer); {time.time() - t0:.0f}s")
        if gain < min_gain:
            break
    log(f"done: {counts[-1]:,} polygons after {len(counts) - 1} iterations, {time.time() - t0:.0f}s -> {out}")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("--thr", type=float, default=0.95, help="cosine of the largest angle between normals that still fuses (0.95 = 18 degrees)")
    ap.add_argument("--out", default=None); ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from mesh_fly import read_ply
    P, C, T = read_ply(a.ply); out = a.out or (a.ply[:-4] + f"_fuse_{a.thr:.3f}")
    run(P, T, a.thr, out, a.iters)


if __name__ == "__main__":
    main()
