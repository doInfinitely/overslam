#!/usr/bin/env python3
"""A synthetic test track for the odometry, in the scene format walk_render.py renders:
a 10 m wide street between two textured walls, flat for 30 m, then a flight of stairs
(14 steps of 0.28 x 0.17 m, 2.38 m rise), a landing, a 10 degree ramp back down and flat
again.  Everything is known exactly, so a walk over it scores the floor odometer's scale
and the stairs handling against the truth.

  python3 testtrack.py /mnt/d/ow_assets/testtrack/testtrack.npz
  walk_render.py --scene .../testtrack.npz --script flat.json --out ... --fps 6

Pose frame as everywhere (x east, y up, z north); the file is in the map frame (z_map = -z)."""
import argparse
import os
import sys

import numpy as np

TEX_DIR = "/mnt/d/ow_assets/maps/Maps/King's Row/D4/Models"
FLOOR_TEX = f"{TEX_DIR}/000000000B8C.00C/Textures/00000000DF15.png"      # stone slabs
WALL_TEX = f"{TEX_DIR}/000000000B1F.00C/Textures/000000000E05.png"       # ornamented stone wall
RISER_TEX = f"{TEX_DIR}/000000000B8C.00C/Textures/000000000E4C.png"      # bordered slabs
STEP_RUN, STEP_RISE, N_STEPS = 0.28, 0.17, 14


class Mesh:
    def __init__(self):
        self.V = []; self.N = []; self.UV = []; self.F = []; self.M = []

    def quad(self, p, mat, n, uv, sub=1):
        """A quad from 4 pose-frame corners (counter-clockwise seen from the side the normal points to),
        split sub x sub, with per-corner UVs."""
        p = np.asarray(p, np.float64); uv = np.asarray(uv, np.float64)
        base = len(self.V)
        for i in range(sub + 1):
            for j in range(sub + 1):
                a, b = i / sub, j / sub
                pt = (1 - a) * ((1 - b) * p[0] + b * p[1]) + a * ((1 - b) * p[3] + b * p[2])
                t = (1 - a) * ((1 - b) * uv[0] + b * uv[1]) + a * ((1 - b) * uv[3] + b * uv[2])
                self.V.append([pt[0], pt[1], -pt[2]]); self.N.append([n[0], n[1], -n[2]]); self.UV.append(t)
        for i in range(sub):
            for j in range(sub):
                k = base + i * (sub + 1) + j
                self.F.append([k, k + 1, k + sub + 2]); self.F.append([k, k + sub + 2, k + sub + 1]); self.M += [mat, mat]

    def fix_winding(self):
        V = np.array(self.V); F = np.array(self.F); N = np.array(self.N)
        for i, f in enumerate(F):
            a, b, c = V[f]; n = np.cross(b - a, c - a)
            if n @ N[f[0]] < 0:
                F[i] = [f[0], f[2], f[1]]
        self.F = F.tolist()

    def save(self, path):
        self.fix_winding()
        V = np.array(self.V, np.float32); F = np.array(self.F, np.uint32)
        np.savez_compressed(path, vertices=V, normals=np.array(self.N, np.float32), uv=np.array(self.UV, np.float32), faces=F,
                            face_material=np.array(self.M, np.int32), face_object=np.zeros(len(F), np.int32),
                            material_albedo=np.array([FLOOR_TEX, WALL_TEX, RISER_TEX], dtype="<U200"), material_alpha=np.zeros(3, bool),
                            material_guid=np.array(["floor", "wall", "riser"], dtype="<U12"))
        return V, F


def floor_strip(m, z0, z1, y0, y1, half=5.0, tile=2.0, mat=0):
    """A floor from z0 (height y0) to z1 (height y1), full width."""
    n = np.array([0.0, 1.0, 0.0]) if y0 == y1 else None
    if n is None:
        d = np.array([0.0, y1 - y0, z1 - z0]); n = np.array([0.0, d[2], -d[1]]); n /= np.linalg.norm(n)
    sub = max(1, int((z1 - z0) / 2.5))
    m.quad([[-half, y0, z0], [half, y0, z0], [half, y1, z1], [-half, y1, z1]], mat, n,
           [[-half / tile, z0 / tile], [half / tile, z0 / tile], [half / tile, z1 / tile], [-half / tile, z1 / tile]], sub=sub)


def build(out):
    m = Mesh(); half = 5.0
    z_stairs = 30.0; rise = N_STEPS * STEP_RISE; z_land = z_stairs + N_STEPS * STEP_RUN
    z_ramp0 = 52.0; z_ramp1 = z_ramp0 + rise / np.tan(np.radians(10.0)); z_end = 90.0
    floor_strip(m, 0.0, z_stairs, 0.0, 0.0)
    for k in range(1, N_STEPS + 1):                                  # riser then tread
        za = z_stairs + (k - 1) * STEP_RUN; ya = (k - 1) * STEP_RISE; yb = k * STEP_RISE
        m.quad([[-half, ya, za], [half, ya, za], [half, yb, za], [-half, yb, za]], 2, [0, 0, -1.0],
               [[-half / 2, ya / 2], [half / 2, ya / 2], [half / 2, yb / 2], [-half / 2, yb / 2]], sub=2)
        floor_strip(m, za, za + STEP_RUN, yb, yb)
    floor_strip(m, z_land, z_ramp0, rise, rise)
    floor_strip(m, z_ramp0, z_ramp1, rise, 0.0)
    floor_strip(m, z_ramp1, z_end, 0.0, 0.0)
    # walls, 7 m tall, both sides and both ends; the floor height along them varies, so start them at -1
    for x, n in ((-half, [1.0, 0, 0]), (half, [-1.0, 0, 0])):
        for z0 in np.arange(0.0, z_end, 5.0):
            z1 = z0 + 5.0
            m.quad([[x, -1.0, z0], [x, -1.0, z1], [x, 6.0, z1], [x, 6.0, z0]], 1, n,
                   [[z0 / 2, -0.5], [z1 / 2, -0.5], [z1 / 2, 3.0], [z0 / 2, 3.0]], sub=2)
    for z, n in ((0.0, [0, 0, 1.0]), (z_end, [0, 0, -1.0])):
        m.quad([[-half, -1.0, z], [half, -1.0, z], [half, 6.0, z], [-half, 6.0, z]], 1, n,
               [[-half / 2, -0.5], [half / 2, -0.5], [half / 2, 3.0], [-half / 2, 3.0]], sub=2)
    V, F = m.save(out)
    print(f"{out}: {len(V)} vertices, {len(F)} triangles; stairs z {z_stairs:.1f}-{z_land:.2f} rise {rise:.2f} m; landing to {z_ramp0}; ramp down to {z_ramp1:.1f}; end {z_end}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    build(a.out)
