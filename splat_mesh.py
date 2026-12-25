#!/usr/bin/env python3
"""A mesh of the map from the owned splat depth (the user's stitch, 2026-12-22): no planes.

Every keyframe contributes the pixels it owns (splat_depth.py: the splat-derived depth where no other camera sees
closer), as world points with the frame's colour.  The points are pooled on a voxel grid of --res so the sampling is
even whatever the viewing distance was.  Two points within the connection resolution (--connect) are connected; the
connections are each point's direct neighbours, the depth-1 part of a spanning tree grown from it.  Three points
whose connections form a clique span a solid triangle.  Every such triangle across the map is the mesh.  Walls come
out as whatever shape the depth gave them, not as one flat plane.

Writes <out>.ply (binary, vertex colours, triangles; x mirrored like splat_export so viewers show it the right way
round) and <out>.cams.json (the capture's camera path, for web/mesh.html).

  python3 splat_mesh.py --data <dataset dir> --sd <map dir with splat_depth/> --out D:/maps/<map>/mesh/<name>.ply
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import cv2
import torch
from scipy.spatial import cKDTree

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from splat_export import export_cams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--sd", required=True, help="map dir holding splat_depth/"); ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.15, help="voxel size the points are pooled on (m)")
    ap.add_argument("--connect", type=float, default=None, help="connection resolution (m); default 1.8 x res")
    ap.add_argument("--d-max", type=float, default=30.0, help="pixels deeper than this are left out (the splat is fog out there)")
    ap.add_argument("--min-votes", type=int, default=1, help="a voxel needs this many pixels to be a point")
    ap.add_argument("--raw-points", action="store_true", help="no pooling, no triangles: every owned pixel as a point with its frame colour (the keyframes rendered together)")
    a = ap.parse_args(); r = a.connect or 1.8 * a.res
    dev = "cuda" if torch.cuda.is_available() else "cpu"; data = Path(a.data); sd = Path(a.sd) / "splat_depth"
    D = np.load(data / "dataset.npz"); K = D["K"]; W = int(D["width"]); H = int(D["height"]); V = D["viewmats"]; names = [str(n) for n in D["names"]]
    Ki = np.linalg.inv(K); vv, uu = np.mgrid[0:H, 0:W]; rays = torch.tensor((np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T).astype(np.float32), device=dev)
    t0 = time.time()
    # ---- pool the owned pixels on the voxel grid (sum of positions and colours per voxel, on the GPU)
    keys = []; sums = []; cols = []; cnts = []; ups = []; kfs = []; blinds = []
    for i, nm in enumerate(names):
        b = int(nm[3:7]); f = sd / f"burst_{b:04d}.npz"
        if not f.exists():
            continue
        z = np.load(f); dep = torch.tensor(z["depth"], device=dev); own = torch.tensor(z["owned"], device=dev); bl = torch.tensor(z["blind"], device=dev) if "blind" in z.files else torch.zeros_like(own)
        ok = own & torch.isfinite(dep) & (dep < a.d_max)
        if not ok.any():
            continue
        Rwc = torch.tensor(V[i, :3, :3], dtype=torch.float32, device=dev); t = torch.tensor(V[i, :3, 3], dtype=torch.float32, device=dev)
        Xw = ((rays * dep[..., None]) @ Rwc) - (t @ Rwc)                          # world = R^T (Xc - t)
        img = torch.tensor(cv2.imread(str(data / "images" / nm))[..., ::-1].copy(), device=dev).float()
        if "up" in z.files:
            up = torch.tensor(z["up"].astype(np.float32), device=dev)                           # the splat's own orientation per pixel, carried by splat_depth
        else:
            # the surface normal at each pixel from the depth map (central differences in the camera frame), its world
            # vertical component tells ground from wall; computed where the keyframe sees the surface densely
            Xc = rays * torch.where(torch.isfinite(dep), dep, torch.ones_like(dep))[..., None]
            R = 6                                                                              # a +-6 pixel stencil: the picked depth is quantised in ~10% bands, and a narrower baseline sits inside one band's plateau, where every surface looks camera-facing
            dx = torch.zeros_like(Xc); dz = torch.zeros_like(Xc); dx[:, R:-R] = Xc[:, 2 * R:] - Xc[:, :-2 * R]; dz[R:-R] = Xc[2 * R:] - Xc[:-2 * R]
            nrm = torch.cross(dx, dz, dim=-1); nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            nrm = nrm * torch.sign((nrm * -Xc).sum(-1, keepdim=True))                            # oriented towards the camera: a floor seen from above points up, a ceiling seen from below points down
            nw = nrm @ Rwc
            valid_n = torch.isfinite(dep); valid_n[:, :R] = False; valid_n[:, -R:] = False; valid_n[:R, :] = False; valid_n[-R:, :] = False
            for sh in ((0, R), (0, -R), (R, 0), (-R, 0)):                                      # a neighbour across a depth jump spoils the normal: require the stencil's depths within 20%
                nb = torch.roll(dep, shifts=sh, dims=(0, 1)); valid_n &= torch.isfinite(nb) & ((nb - dep).abs() < 0.35 * dep)
            up = torch.where(valid_n, nw[..., 1], torch.zeros_like(dep))                        # signed: +1 a floor, -1 a ceiling, 0 a wall or untagged
        P = Xw[ok]; C = img[ok]; U = up[ok]
        g = torch.floor(P / a.res).long(); key = (g[:, 0] + 100000) * 4_000_000_000 + (g[:, 1] + 100000) * 40_000 + (g[:, 2] + 100000)
        keys.append(key); sums.append(P); cols.append(C); cnts.append(torch.ones(len(P), device=dev)); ups.append(U); kfs.append(torch.full((len(P),), i, dtype=torch.int32, device=dev)); blinds.append(bl[ok])
    key = torch.cat(keys); P = torch.cat(sums); C = torch.cat(cols); n_px = len(key); UPS = torch.cat(ups)
    if a.raw_points:
        out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); pm = P.cpu().numpy().astype(np.float32); pm[:, 0] *= -1; cm = C.cpu().numpy().clip(0, 255).astype(np.uint8)
        um = UPS.cpu().numpy().astype(np.float32); km = torch.cat(kfs).cpu().numpy().astype(np.uint16); bm = torch.cat(blinds).cpu().numpy().astype(np.uint8)
        # kf: the owning keyframe's index into the .cams.json path; fx: the owner's focal length in pixels, so a reader can
        # tell how many points a real surface would have produced at each point's distance
        hdr = ("ply\nformat binary_little_endian 1.0\n" + f"comment fx {float(K[0, 0]):.3f}\ncomment width {W}\nelement vertex {n_px}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float up\nproperty ushort kf\nproperty uchar blind\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n")
        vert = np.zeros(n_px, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("up", "<f4"), ("kf", "<u2"), ("blind", "u1")]); vert["x"], vert["y"], vert["z"] = pm[:, 0], pm[:, 1], pm[:, 2]; vert["r"], vert["g"], vert["b"] = cm[:, 0], cm[:, 1], cm[:, 2]; vert["up"] = um; vert["kf"] = km; vert["blind"] = bm
        print(f"{int(bm.sum()):,} of the points come from under the gun/HUD mask (the splat's own surface there)")
        with open(out, "wb") as fh:
            fh.write(hdr.encode()); fh.write(vert.tobytes())
        export_cams(data, str(out).replace(".ply", ".cams.json")); print(f"{n_px:,} owned pixels as points -> {out} ({out.stat().st_size / 1e6:.0f} MB); {time.time() - t0:.0f}s"); return
    uk, inv = torch.unique(key, return_inverse=True); nv = len(uk)
    pos = torch.zeros((nv, 3), device=dev).index_add_(0, inv, P); col = torch.zeros((nv, 3), device=dev).index_add_(0, inv, C); cnt = torch.zeros(nv, device=dev).index_add_(0, inv, torch.ones(n_px, device=dev))
    keep = cnt >= a.min_votes; pos = (pos[keep] / cnt[keep, None]).cpu().numpy(); col = (col[keep] / cnt[keep, None]).cpu().numpy().clip(0, 255).astype(np.uint8); n = len(pos)
    print(f"{n_px:,} owned pixels from {len(keys)} keyframes -> {n:,} points on a {a.res} m grid; {time.time() - t0:.0f}s", flush=True)
    # ---- connections: every pair within the connection resolution
    tree = cKDTree(pos); E = tree.query_pairs(r, output_type="ndarray"); E = np.sort(E, axis=1); E = E[np.lexsort((E[:, 1], E[:, 0]))]
    deg = np.bincount(E.ravel(), minlength=n)
    print(f"{len(E):,} connections within {r:.2f} m; neighbours per point median {np.median(deg):.0f}, p90 {np.percentile(deg, 90):.0f}; isolated points {(deg == 0).sum():,}", flush=True)
    # ---- solid triangles: three points whose connections form a clique.  For each point i take its neighbours j < k
    # (both > i); the triple is a triangle when (j, k) is itself a connection.
    ekey = E[:, 0].astype(np.int64) * n + E[:, 1]                                   # sorted (lexsort above)
    order = np.argsort(E[:, 0], kind="stable"); starts = np.searchsorted(E[:, 0], np.arange(n + 1))
    tris = []
    chunk = 200_000
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        # neighbours j > i of each i in the chunk: the edges whose first vertex is i
        ii = np.repeat(np.arange(lo, hi), starts[lo + 1:hi + 1] - starts[lo:hi]); jj = E[starts[lo]:starts[hi], 1]
        # all pairs (j, k) among the neighbours of the same i: group by i
        cnt_i = starts[lo + 1:hi + 1] - starts[lo:hi]; offs = np.cumsum(np.r_[0, cnt_i])
        pairs_i = []; pairs_j = []; pairs_k = []
        maxd = int(cnt_i.max()) if len(cnt_i) else 0
        for a_ in range(maxd):
            for b_ in range(a_ + 1, maxd):
                sel = cnt_i > b_
                if not sel.any():
                    break
                base = offs[:-1][sel]; pairs_i.append(np.arange(lo, hi)[sel]); pairs_j.append(jj[base + a_]); pairs_k.append(jj[base + b_])
        if not pairs_i:
            continue
        pi = np.concatenate(pairs_i); pj = np.concatenate(pairs_j); pk = np.concatenate(pairs_k)
        lo_jk = np.minimum(pj, pk); hi_jk = np.maximum(pj, pk); k2 = lo_jk.astype(np.int64) * n + hi_jk
        idx = np.searchsorted(ekey, k2); found = (idx < len(ekey)) & (ekey[np.minimum(idx, len(ekey) - 1)] == k2)
        tris.append(np.stack([pi[found], lo_jk[found], hi_jk[found]], 1))
    T = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    used = np.zeros(n, bool); used[T.ravel()] = True
    print(f"{len(T):,} solid triangles; {used.sum():,} of {n:,} points lie on one ({100 * used.mean():.0f}%); {time.time() - t0:.0f}s", flush=True)
    # ---- the mesh file: x mirrored for right-handed viewers (splat_export does the same)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pm = pos.astype(np.float32).copy(); pm[:, 0] *= -1
    hdr = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
           + f"element face {len(T)}\nproperty list uchar int vertex_indices\nend_header\n")
    vert = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vert["x"], vert["y"], vert["z"] = pm[:, 0], pm[:, 1], pm[:, 2]; vert["r"], vert["g"], vert["b"] = col[:, 0], col[:, 1], col[:, 2]
    face = np.zeros(len(T), dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")]); face["n"] = 3; face["a"], face["b"], face["c"] = T[:, 0], T[:, 1], T[:, 2]
    with open(out, "wb") as fh:
        fh.write(hdr.encode()); fh.write(vert.tobytes()); fh.write(face.tobytes())
    k = export_cams(data, str(out).replace(".ply", ".cams.json"))
    json.dump(dict(points=n, connections=int(len(E)), triangles=int(len(T)), res=a.res, connect=r, d_max=a.d_max, pixels=n_px), open(str(out).replace(".ply", ".json"), "w"))
    print(f"-> {out} ({out.stat().st_size / 1e6:.0f} MB), .cams.json ({k} frames); done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
