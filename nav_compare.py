"""Ground agreement between two owned-point files (offline splat-based vs live DepthAnything-based) on the same map."""
import sys, json, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from slice_view import read_any_ply
from nav_core import GroundWorld, NavParams
def world(ply):
    P, C, S, X = read_any_ply(ply); east = -P[:, 0]; pts = np.stack([east, P[:, 1], P[:, 2]], 1)
    cams = np.array(json.load(open(ply[:-4] + ".cams.json"))["pos"], np.float32); cams[:, 0] *= -1; kf = X["kf"]; dh = cams[kf, 1] - P[:, 1]
    t = time.time(); w = GroundWorld(pts, dh, NavParams(), walked=cams); print(f"{ply.split('/')[-1]}: {w.summary()} ({time.time() - t:.0f}s)", flush=True); return w
A = world(sys.argv[1]); B = world(sys.argv[2])
def cells(w, main_only=True):
    idx = np.flatnonzero(w.main) if main_only else np.arange(w.nodes["n"]); xyz = w.xyz(idx); return xyz
a = cells(A); b = cells(B)
from scipy.spatial import cKDTree
def cover(src, dst, name):
    t = cKDTree(np.stack([dst[:, 0], dst[:, 2], dst[:, 1] * 2.0], 1)); d, _ = t.query(np.stack([src[:, 0], src[:, 2], src[:, 1] * 2.0], 1), k=1)
    tp = cKDTree(dst[:, [0, 2]]); dp, jp = tp.query(src[:, [0, 2]], k=1); dz = np.abs(src[:, 1] - dst[jp, 1]); near = dp <= 0.3
    print(f"  {name}: {100 * np.mean(d <= 0.4):.0f}% of {len(src):,} cells have a counterpart within 0.4 m in plan and 0.2 m in height; {100 * near.mean():.0f}% have one in plan within 0.3 m, and of those the height differs by median {np.median(dz[near]):.2f} m (p90 {np.percentile(dz[near], 90):.2f}); {100 * np.mean(near & (dz <= 0.25)):.0f}% agree within 0.25 m", flush=True)
cover(a, b, f"{sys.argv[1].split('/')[-1]} -> {sys.argv[2].split('/')[-1]}"); cover(b, a, f"{sys.argv[2].split('/')[-1]} -> {sys.argv[1].split('/')[-1]}")
