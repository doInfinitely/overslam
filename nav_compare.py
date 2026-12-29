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
# the second world's heights against the first's by distance from the nearest camera, and both against the walked floor under the cameras
def cams_of(ply):
    c = np.array(json.load(open(ply[:-4] + ".cams.json"))["pos"], np.float32); c[:, 0] *= -1; return c
camsA, camsB = cams_of(sys.argv[1]), cams_of(sys.argv[2])
tp = cKDTree(a[:, [0, 2]]); dp, j = tp.query(b[:, [0, 2]], k=1); ok = dp <= 0.3; dz = b[ok, 1] - a[j[ok], 1]; dcam, _ = cKDTree(camsB[:, [0, 2]]).query(b[ok][:, [0, 2]], k=1)
print("  second - first ground height by distance from the nearest camera:", "; ".join(f"{lo}-{hi} m: |dz| median {np.median(np.abs(dz[(dcam >= lo) & (dcam < hi)])):.2f}" for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 20)) if ((dcam >= lo) & (dcam < hi)).sum() > 50), flush=True)
for name, x, cams in (("first", a, camsA), ("second", b, camsB)):
    t = cKDTree(x[:, [0, 2]]); d, k = t.query(cams[:, [0, 2]], k=1); m = d <= 0.4; dzc = x[k[m], 1] - (cams[m, 1] - 1.32)
    print(f"  {name}: ground under {m.sum()} of {len(cams)} cameras, |ground - walked floor| median {np.median(np.abs(dzc)):.2f} m, p90 {np.percentile(np.abs(dzc), 90):.2f}", flush=True)
