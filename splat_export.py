#!/usr/bin/env python3
"""Export a trained splat as a standard 3D Gaussian Splatting .ply for viewers, with the camera path beside it.

Viewers are right-handed (three.js, SuperSplat, the browser page web/splat.html served by splat_server.py); the map's
world frame (x east, y up, z north) is left-handed.  So the export mirrors x: a Gaussian at world (x, y, z) is written
at (-x, y, z) and its orientation quaternion (w, qx, qy, qz) becomes (w, qx, -qy, -qz), the same ellipsoid seen in a
mirror, which keeps the covariance P R S S R' P' with P = diag(-1, 1, 1).  <out>.cams.json holds the dataset's camera
centres and forward axes, mirrored the same way, so the page can start where the capture started and ride its path.

  python3 splat_export.py <dataset dir> <run dir> <out.ply> [first frame] [last frame]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROPS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
C0 = 0.28209479177387814


def export_ply(run: str | Path, out_ply: str | Path, min_opacity: float = 0.01) -> int:      # 0.01: 58 dB from the full set on kr6, 0.05 was 35 dB
    Z = np.load(Path(run) / "splat.npz")
    keep = Z["opacities"] > min_opacity
    m = Z["means"][keep].astype(np.float32).copy(); dc = ((Z["colors"][keep] - 0.5) / C0).astype(np.float32)
    o = np.clip(Z["opacities"][keep], 1e-4, 1 - 1e-4); op = np.log(o / (1 - o)).astype(np.float32)
    sc = np.log(np.clip(Z["scales"][keep], 1e-6, None)).astype(np.float32); q = Z["quats"][keep].astype(np.float32).copy()     # w, x, y, z
    m[:, 0] *= -1; q[:, 2] *= -1; q[:, 3] *= -1                                                                             # left-handed world -> right-handed viewer
    hdr = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(m)}\n" + "".join(f"property float {p}\n" for p in PROPS) + "end_header\n"
    with open(out_ply, "wb") as fh:
        fh.write(hdr.encode()); fh.write(np.concatenate([m, np.zeros_like(m), dc, op[:, None], sc, q], 1).astype(np.float32).tobytes())
    return len(m)


def export_cams(dataset: str | Path, out_json: str | Path, lo: int = 0, hi: int | None = None) -> int:
    D = np.load(Path(dataset) / "dataset.npz"); V = D["viewmats"]; hi = len(V) if hi is None else min(hi, len(V))
    pos = []; fwd = []
    for M in V[lo:hi]:
        Rwc = M[:3, :3]; C = -Rwc.T @ M[:3, 3]; f = Rwc[2, :]                     # the camera's forward axis in the world
        pos.append([round(float(-C[0]), 3), round(float(C[1]), 3), round(float(C[2]), 3)]); fwd.append([round(float(-f[0]), 4), round(float(f[1]), 4), round(float(f[2]), 4)])
    Path(out_json).write_text(json.dumps(dict(mirrored_x=True, first=lo, pos=pos, fwd=fwd), separators=(",", ":")))
    return hi - lo


def export(dataset, run, out_ply, lo=0, hi=None):
    n = export_ply(run, out_ply); k = export_cams(dataset, str(out_ply).replace(".ply", ".cams.json"), lo, hi)
    print(f"{n:,} Gaussians -> {out_ply} (+ .cams.json, {k} frames)")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(sys.argv[5]) if len(sys.argv) > 5 else None)
