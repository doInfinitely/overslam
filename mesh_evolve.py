#!/usr/bin/env python3
"""Gradient descent on a mesh's vertices (splat_mesh.py's .ply), triangles fixed, snapshots for mesh_fly.py's scrubber.

Three energies, weighted by flags: the surface area (the sum of triangle areas; shrinking it irons crumples flat), the
hole area (each small boundary loop, an edge that belongs to one triangle only, as a fan about its centroid; shrinking
it draws holes shut) and stay-put (the squared displacement from the start, which keeps the rest of the map where it
was).  Adam, so a vertex moves about --lr metres a step whatever the gradient's scale; the weights decide the balance.
Every --snap-every steps the positions are written to <out>/step_NNNN.npy (float16) with a meta.json; mesh_fly.py
--evolve <out> scrubs through them, live while this is still running.

  python3 mesh_evolve.py <mesh.ply> --out <dir> --w-area 1 --w-stay 0.5 --steps 300        # surface area
  python3 mesh_evolve.py <mesh.ply> --out <dir> --w-hole 1 --w-stay 0.5 --steps 300        # hole area
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_fly import read_ply


def boundary_loops(T, nv, max_edges):
    """Boundary edges (in exactly one triangle) grouped into connected components; components with more than
    max_edges edges (the outer rim, the sky) are left alone.  Returns (edges (nb,2), component id per edge, n components)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E.sort(axis=1)
    key = E[:, 0].astype(np.int64) * nv + E[:, 1]; uk, cnt = np.unique(key, return_counts=True)
    bk = uk[cnt == 1]; be = np.stack([bk // nv, bk % nv], 1)
    g = coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(nv, nv)); ncomp, lab = connected_components(g, directed=False)
    comp = lab[be[:, 0]]; size = np.bincount(comp, minlength=ncomp); present = size > 0
    keep = size[comp] <= max_edges; be = be[keep]; comp = comp[keep]
    _, comp = np.unique(comp, return_inverse=True)
    return be, comp, int(comp.max()) + 1 if len(comp) else 0, int((present & (size <= max_edges)).sum()), int((size > max_edges).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300); ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--snap-every", type=int, default=5)
    ap.add_argument("--w-area", type=float, default=0.0); ap.add_argument("--w-hole", type=float, default=0.0); ap.add_argument("--w-stay", type=float, default=0.5)
    ap.add_argument("--max-hole-edges", type=int, default=60, help="boundary loops longer than this are not holes (the rim, the sky)")
    a = ap.parse_args(); dev = "cuda"; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    P0, C, T = read_ply(a.ply); nv = len(P0); T = T.astype(np.int64)
    be, comp, ncomp, n_small, n_big = boundary_loops(T, nv, a.max_hole_edges)
    print(f"{nv:,} vertices, {len(T):,} triangles; boundary: {len(be):,} edges in {n_small} holes (<= {a.max_hole_edges} edges) and {n_big} larger rims left alone; {time.time() - t0:.0f}s", flush=True)
    X0 = torch.tensor(P0, device=dev); X = X0.clone().requires_grad_(True); Tt = torch.tensor(T, device=dev)
    bet = torch.tensor(be, device=dev); compt = torch.tensor(comp, device=dev); nb = len(be)
    opt = torch.optim.Adam([X], lr=a.lr)
    def energies(X):
        e_area = 0.5 * torch.cross(X[Tt[:, 1]] - X[Tt[:, 0]], X[Tt[:, 2]] - X[Tt[:, 0]], dim=1).norm(dim=1)
        if nb:
            csum = torch.zeros((ncomp, 3), device=dev).index_add_(0, compt, X[bet[:, 0]]); cn = torch.zeros(ncomp, device=dev).index_add_(0, compt, torch.ones(nb, device=dev))
            c = (csum / cn[:, None])[compt]; e_hole = 0.5 * torch.cross(X[bet[:, 0]] - c, X[bet[:, 1]] - c, dim=1).norm(dim=1)
        else:
            e_hole = torch.zeros(1, device=dev)
        e_stay = ((X - X0) ** 2).sum(1)
        return e_area, e_hole, e_stay
    json.dump(dict(ply=str(a.ply), steps=a.steps, lr=a.lr, snap_every=a.snap_every, w_area=a.w_area, w_hole=a.w_hole, w_stay=a.w_stay, max_hole_edges=a.max_hole_edges, holes=n_small), open(out / "meta.json", "w"))
    np.save(out / "step_0000.npy", P0.astype(np.float16))
    for it in range(1, a.steps + 1):
        e_area, e_hole, e_stay = energies(X)
        loss = a.w_area * e_area.sum() / len(T) + a.w_hole * e_hole.sum() / max(nb, 1) + a.w_stay * e_stay.mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % a.snap_every == 0 or it == a.steps:
            np.save(out / f"step_{it:04d}.npy", X.detach().cpu().numpy().astype(np.float16))
        if it % 25 == 0 or it == 1 or it == a.steps:
            with torch.no_grad():
                d = (X - X0).norm(dim=1)
            print(f"  step {it}: surface {float(e_area.sum()):,.0f} m², holes {float(e_hole.sum()):,.1f} m², moved median {float(d.median()):.3f} m p90 {float(torch.quantile(d[::97], 0.9)):.3f} max {float(d.max()):.2f}; {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
