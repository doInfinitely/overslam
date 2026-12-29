"""nav_live: the small, fast version of the owned-points pipeline, for path planning beside the live mapper.

No splat.  Each keyframe the live mapper writes (frames/burst_NNNN/depth.npz: DepthAnything + pose) becomes metric
depth through its floor line (the same fit the dataset exporter uses), is masked for the HUD and the gun, and its
pixels become points in the map frame.  Ownership is kept incrementally: every keyframe holds, per pixel, the
distance of the nearest camera that sees that point (visibility against the other keyframe's tangent plane, as in
splat_depth.py); a new keyframe updates its neighbours' records and takes its own.  A pixel is owned by its keyframe
while no other camera is closer by more than the margin.

Every few keyframes the owned points of the cameras around the player, with how high their owner stood over them,
feed nav_core.GroundWorld, which gives the walkable ground, the step graph, the frontier and paths inside a window
around the player.  --replay runs a finished map in order at full speed and reports the timing; --test runs the
offline checks (random street routes, a given route) on a world built from every keyframe at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

import carto_geom as G
from nav_core import GlobalWorld, GroundWorld, NavParams
from stereo_points import rot_world_to_cam


class KeyframeStore:
    """Depth, camera and nearest-seeing-camera distance per keyframe, on the device; ownership falls out of it."""

    def __init__(self, K, W, H, device, reach=20.0, margin=0.01, tol=0.03, abs_tol=0.04, max_neighbours=48):
        self.K = K; self.W = W; self.H = H; self.dev = device; self.reach = reach; self.margin = margin; self.tol = tol; self.abs_tol = abs_tol; self.max_neighbours = max_neighbours
        Ki = np.linalg.inv(K); vv, uu = np.mgrid[0:H, 0:W]; self.rays = torch.tensor((np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T).astype(np.float32), device=device)
        self.depth = []; self.best = []; self.cams = []; self.R = []; self.n_px = []; self.colour = []

    def _points(self, k):
        d = self.depth[k].float(); Xc = self.rays * d[..., None]; return Xc @ self.R[k] + self.cams[k], Xc.norm(dim=-1), torch.isfinite(d)

    def _normals(self, k):
        d = self.depth[k].float(); R = 2; fin = torch.isfinite(d); X = self.rays * torch.where(fin, d, torch.ones_like(d))[..., None]
        dx = torch.zeros_like(X); dz = torch.zeros_like(X); dx[:, R:-R] = X[:, 2 * R:] - X[:, :-2 * R]; dz[R:-R] = X[2 * R:] - X[:-2 * R]
        nrm = torch.cross(dx, dz, dim=-1); nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ok = fin.clone(); ok[:, :R] = False; ok[:, -R:] = False; ok[:R] = False; ok[-R:] = False
        for sh in ((0, R), (0, -R), (R, 0), (-R, 0)):
            nb = torch.roll(d, shifts=sh, dims=(0, 1)); ok &= torch.isfinite(nb) & ((nb - d).abs() < 0.2 * d)
        return torch.where(ok[..., None], nrm @ self.R[k], torch.zeros_like(nrm))                      # camera -> world

    def _seen_by(self, j, Xw, nj):
        """Which world points lie on keyframe j's surface: within tol of its tangent plane at the pixel they project to."""
        Xj = (Xw - self.cams[j]) @ self.R[j].T; z = Xj[..., 2]; K = self.K
        u = Xj[..., 0] / z.clamp(min=1e-6) * K[0, 0] + K[0, 2]; v = Xj[..., 1] / z.clamp(min=1e-6) * K[1, 1] + K[1, 2]
        inside = (z > 0.3) & (u >= 0) & (u <= self.W - 1) & (v >= 0) & (v <= self.H - 1); ui = u.round().long().clamp(0, self.W - 1); vi = v.round().long().clamp(0, self.H - 1)
        dj = self.depth[j][vi, ui].float(); Xs = (self.rays[vi, ui] * dj[..., None]) @ self.R[j] + self.cams[j]; n_ = nj[vi, ui]; has = n_.norm(dim=-1) > 0.5
        dev = torch.where(has, ((Xw - Xs) * n_).sum(-1).abs(), (dj - z).abs())
        return inside & torch.isfinite(dj) & (dev < self.tol * z + self.abs_tol), (Xw - self.cams[j]).norm(dim=-1)

    def add(self, depth_np, C, R_w2c, colour_np=None):
        """A new keyframe: its own best from the neighbours, and the neighbours' best from it."""
        k = len(self.depth); self.depth.append(torch.tensor(depth_np, dtype=torch.float16, device=self.dev)); self.cams.append(torch.tensor(C, dtype=torch.float32, device=self.dev))
        self.colour.append(torch.tensor(colour_np, dtype=torch.uint8, device=self.dev) if colour_np is not None else None)
        self.R.append(torch.tensor(R_w2c, dtype=torch.float32, device=self.dev)); Xw, dist, fin = self._points(k); self.n_px.append(int(fin.sum()))
        best = dist.clone(); nk = self._normals(k)
        if k:
            dcam = torch.stack(self.cams[:k]).sub(self.cams[k]).norm(dim=1); near = torch.nonzero(dcam < self.reach).flatten()
            if len(near) > self.max_neighbours:                                                   # the nearest cameras compete; the far ones rarely win a pixel
                near = near[torch.argsort(dcam[near])[:self.max_neighbours]]
            near = near.tolist()
        else:
            near = []
        for j in near:
            nj = self._normals(j)
            seen, dj = self._seen_by(j, Xw, nj); best = torch.where(seen & (dj < best), dj, best)                 # j sees k's points, closer
            Xj, dist_j, _ = self._points(j); seen_k, dk = self._seen_by(k, Xj, nk); bj = self.best[j].float()
            self.best[j] = torch.where(seen_k & (dk < bj), dk, bj).half()                                       # k sees j's points, closer
        self.best.append(best.half()); return k, len(near)

    def move(self, k, C, R_w2c):
        """The mapper rewrote this keyframe's pose (a rewind after a wall): the same depth from the new place, re-owned."""
        self.cams[k] = torch.tensor(C, dtype=torch.float32, device=self.dev); self.R[k] = torch.tensor(R_w2c, dtype=torch.float32, device=self.dev); return self._reown(k)

    def replace(self, k, depth_np):
        """A keyframe's depth re-derived later (the refiner, an offline splat pass): its record is rebuilt against the
        neighbours and the neighbours take its new points into theirs.  (Points its old depth had taken from a neighbour
        stay with that neighbour's record until the next full pass; a hole at worst, never a duplicate.)"""
        self.depth[k] = torch.tensor(depth_np, dtype=torch.float16, device=self.dev); return self._reown(k)

    def _reown(self, k):
        Xw, dist, fin = self._points(k); self.n_px[k] = int(fin.sum()); best = dist.clone(); nk = self._normals(k)
        dcam = torch.stack(self.cams).sub(self.cams[k]).norm(dim=1); dcam[k] = 1e9; near = torch.nonzero(dcam < self.reach).flatten()
        if len(near) > self.max_neighbours:
            near = near[torch.argsort(dcam[near])[:self.max_neighbours]]
        for j in near.tolist():
            nj = self._normals(j); seen, dj = self._seen_by(j, Xw, nj); best = torch.where(seen & (dj < best), dj, best)
            Xj, dist_j, _ = self._points(j); seen_k, dk = self._seen_by(k, Xj, nk); bj = self.best[j].float(); self.best[j] = torch.where(seen_k & (dk < bj), dk, bj).half()
        self.best[k] = best.half(); return len(near)

    def owned(self, k):
        Xw, dist, fin = self._points(k); return fin & (self.best[k].float() >= (1.0 - self.margin) * dist), Xw

    def pooled_points(self, ks, res=0.12, box=None):
        """The owned points of these keyframes pooled on a res grid: mean position and colour per cell, as numpy."""
        sums = None
        for k in ks:
            own, Xw = self.owned(k); pts = Xw[own]
            if box is not None:
                inb = (pts[:, 0] - box[0]).abs() <= box[2]; inb &= (pts[:, 2] - box[1]).abs() <= box[2]; pts = pts[inb]
            else:
                inb = None
            col = self.colour[k][own][inb] if (self.colour[k] is not None and inb is not None) else (self.colour[k][own] if self.colour[k] is not None else torch.full((len(pts), 3), 160, dtype=torch.uint8, device=self.dev))
            key = (torch.floor(pts / res).long() + (1 << 19)); key = (key[:, 0] << 40) | (key[:, 1] << 20) | key[:, 2]
            cur = torch.cat([pts, col.float(), torch.ones((len(pts), 1), device=self.dev)], 1)
            sums = cur if sums is None else torch.cat([sums, cur]); keys = key if sums is cur else torch.cat([keys, key])
            if len(sums) > 6_000_000:                                                            # pool as we go to bound memory
                uk, inv = torch.unique(keys, return_inverse=True); acc = torch.zeros((len(uk), 7), device=self.dev).index_add_(0, inv, sums); sums, keys = acc, uk
        if sums is None or not len(sums):
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        uk, inv = torch.unique(keys, return_inverse=True); acc = torch.zeros((len(uk), 7), device=self.dev).index_add_(0, inv, sums)
        n_ = acc[:, 6:7]; pos = (acc[:, :3] / n_).cpu().numpy().astype(np.float32); col = (acc[:, 3:6] / n_).clamp(0, 255).cpu().numpy().astype(np.uint8); return pos, col

    def owned_points(self, ks, box=None):
        """Owned points of these keyframes as numpy (N,3) east/up/north, with the owner's height above each, and the keyframe
        index; box = (e0, e1, n0, n1) keeps only the points inside it."""
        P = []; dh = []; kf = []
        for k in ks:
            own, Xw = self.owned(k); pts = Xw[own]
            if box is not None:
                inb = (pts[:, 0] >= box[0]) & (pts[:, 0] <= box[1]) & (pts[:, 2] >= box[2]) & (pts[:, 2] <= box[3]); pts = pts[inb]
            P.append(pts.cpu().numpy()); dh.append((self.cams[k][1] - pts[:, 1]).cpu().numpy()); kf.append(np.full(len(pts), k, np.int32))
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        return np.concatenate(P), np.concatenate(dh), np.concatenate(kf)


def metric_depth(md, burst, K, W, H, cam_h, pose, mask, d_max, fit_cache, prefer_splat=False):
    """DepthAnything of a keyframe in metres at W x H: the floor line fixes scale and shift (as splat_dataset does), the HUD/gun masked.
    With prefer_splat, a refined frames/burst_NNNN/splat_depth.npz from splat_refine.py is used instead when present."""
    sp = md / "frames" / f"burst_{burst:04d}" / "splat_depth.npz"
    if prefer_splat and sp.exists():
        try:
            zs = np.load(sp); dep = zs["depth"].astype(np.float32)
            if dep.shape != (H, W):
                dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
            dep[~np.isfinite(dep) | (dep > d_max) | mask] = np.nan; return dep, "splat"
        except Exception:
            pass
    z = np.load(md / "frames" / f"burst_{burst:04d}" / "depth.npz"); raw = z["da_raw"].astype(np.float32)
    if raw.shape != (H, W):
        raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
    fit = G.fit_floor_disparity(raw, K, cam_h=cam_h, step=2, pitch=float(pose[4]), min_pts=100)
    if fit is not None and fit["frac"] >= 0.3:
        a_, b_ = fit["a"], fit["b"]; far = float(np.percentile(raw[np.isfinite(raw)], 1.0)) - 0.02
        if b_ > far:                                                                    # the shift must stay under the far end of the frame (plane_view.View does the same)
            b_ = far; a_ = float(cam_h * np.median((raw[fit["rows"], fit["cols"]][fit["inlier"]] - far) / np.maximum(G.floor_candidate_grid(H, W, 2, K, float(pose[4]))[2][fit["inlier"]], 1e-3)))
        fit_cache["last"] = (a_, b_); src = "floor"
    elif "last" in fit_cache:
        a_, b_ = fit_cache["last"]; src = "previous floor"
    else:
        a_, b_ = fit_cache.get("global", (1.0, 0.0)); src = "global scale"
    dep = G.da_to_metric(raw, a_, b_, d_min=0.3, d_max=d_max); dep[mask] = np.nan; return dep, src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps")
    ap.add_argument("--width", type=int, default=640, help="working width of the depth maps (the live mapper writes 1280)")
    ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--d-max", type=float, default=8.0, help="points farther than this from their camera are dropped (m); DepthAnything's floor line holds to about 6 m and keyframes come every metre, and on kr6 8 m gave the cleanest routes")
    ap.add_argument("--reach", type=float, default=20.0, help="cameras within this distance compete for ownership (m)")
    ap.add_argument("--owner-margin", type=float, default=0.01)
    ap.add_argument("--max-neighbours", type=int, default=48, help="at most this many of the nearest cameras compete for a new keyframe's pixels (ownership cost is linear in it)")
    ap.add_argument("--tile", type=float, default=16.0, help="the world is rebuilt in tiles of this size (m); a new keyframe dirties the tiles within --d-max of it")
    ap.add_argument("--points-every", type=int, default=2, help="write the viewer's pooled points every this many rebuilds (the whole map each time)")
    ap.add_argument("--rebuild-every", type=int, default=10, help="rebuild the ground world every this many keyframes")
    ap.add_argument("--max-kf", type=int, default=None); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true", help="run the map's keyframes in order at full speed")
    ap.add_argument("--tail", action="store_true", help="run beside the live mapper: take keyframes as they appear, forever")
    ap.add_argument("--rebuild-secs", type=float, default=3.0, help="with --tail: also rebuild when this long has passed since the last rebuild and keyframes arrived")
    ap.add_argument("--test", action="store_true", help="at the end: a world from every keyframe, 40 random routes, the --route")
    ap.add_argument("--route", default=None, help="east,north,height:east,north,height to plan at the end")
    ap.add_argument("--dump-ply", default=None, help="write every owned point (with kf) as a .ply slice_view can open")
    ap.add_argument("--state", default=None, help="write the window's ground, frontier and path here (.npz) after each rebuild (default with --tail: maps/<map>/nav_state.npz, where map_server serves it as /api/nav)")
    ap.add_argument("--prefer-splat", action="store_true", help="use a keyframe's re-derived splat_depth.npz (splat_refine.py live, or splat_depth.py offline) instead of DepthAnything when it exists; with --tail, files that appear later replace the keyframe's depth in place")
    ap.add_argument("--scan-per-round", type=int, default=40, help="with --tail --prefer-splat: how many keyframes' re-derived files are checked per round")
    ap.add_argument("--points-res", type=float, default=0.2, help="with --state: also write the map's owned points pooled at this resolution (m) for the viewer (maps/<map>/nav_points.npz; 0: off)")
    ap.add_argument("--start-snap", type=float, default=4.0, help="a start on a scrap not in the main piece is moved to the nearest main-piece cell within this distance (m)")
    ap.add_argument("--goal-snap", type=float, default=4.0, help="a goal off the ground is moved to the nearest frontier cell (else main-piece cell) within this distance (m)")
    ap.add_argument("--goal", default=None, help="east,north[,height]: plan to this after each rebuild (otherwise maps/<map>/nav_goal.json, which the page sets)")
    ap.add_argument("--voxel", type=float, default=0.25)
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map; waited = False
    while a.tail and not all((md / f).exists() for f in ("burst_poses.npy", "calibration.json")):        # a fresh map: the mapper writes these with its first keyframe
        if not waited:
            print(f"waiting for the first keyframe of {md}", flush=True); waited = True
        time.sleep(1.0)
    P = None
    while P is None:
        try:
            P = np.load(md / "burst_poses.npy").astype(np.float64)
        except Exception as e:                                                                 # being written: again in a moment
            if not a.tail:
                raise
            time.sleep(0.5)
    n = len(P) if a.max_kf is None else min(len(P), a.max_kf)
    if a.tail and not a.state:
        a.state = str(md / "nav_state.npz")
    cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md); W = a.width; H = int(round(W * 9 / 16)); K = G.intrinsics(G.focal_from_fov(a.fov, W), W, H)
    masks = G.load_screen_masks(md / "masks.npz", (H, W)); mask = masks["any"] if masks is not None else np.zeros((H, W), bool)
    print(f"{a.map}: {n} keyframes, {W}x{H}, cam_h {cam_h:.2f}, device {a.device}, HUD mask covers {100 * mask.mean():.0f}%", flush=True)
    store = KeyframeStore(K, W, H, a.device, reach=a.reach, margin=a.owner_margin, max_neighbours=a.max_neighbours); params = NavParams(voxel=a.voxel); fit_cache = {}
    cal = md / "calibration.json"
    if cal.exists():
        fit_cache["global"] = (float(json.loads(cal.read_text()).get("da_scale", 1.0)), 0.0)
    cams_world = []; t_ingest = []; t_own = []; t_build = []; srcs = {}; state = dict(world=None, last_build=0.0, since_build=0, done=set(), dirty=set())
    kf_burst = []; ingested_at = []; replaced_at = {}; kf_pose = []; fails = {}
    gw = GlobalWorld(params, tile=a.tile)
    def ingest(b, pose):
        t0 = time.time(); C = np.array([pose[0], cam_h + pose[1], pose[2]]); R = rot_world_to_cam(float(pose[3]), float(pose[4]))
        dep, src = metric_depth(md, b, K, W, H, cam_h, pose, mask, a.d_max, fit_cache, prefer_splat=a.prefer_splat); srcs[src] = srcs.get(src, 0) + 1
        img = cv2.imread(str(md / "frames" / f"burst_{b:04d}" / "f00.jpg")); colour = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].copy() if img is not None else None; t1 = time.time()
        k, nn = store.add(dep, C, R, colour); cams_world.append(C); t_ingest.append(t1 - t0); t_own.append(time.time() - t1); state["since_build"] += 1; state["done"].add(b); kf_burst.append(b); ingested_at.append(time.time()); kf_pose.append(np.array(pose[:5], np.float64))
        state["dirty"] |= gw.tiles_in_disc(float(C[0]), float(C[2]), a.d_max + 0.5)                 # its points, and the points it may have taken, lie within d_max of it
        return k, nn, C
    def points_in_box(e0, e1, n0, n1):
        cw = np.array(cams_world); ce, cn = (e0 + e1) / 2, (n0 + n1) / 2; half = math.hypot(e1 - e0, n1 - n0) / 2 + a.d_max
        ks = [j for j in range(len(cw)) if math.hypot(cw[j][0] - ce, cw[j][2] - cn) < half]
        pts, dh, kf = store.owned_points(ks, box=(e0, e1, n0, n1)); return pts, dh
    def rebuild(k, nn, C):
        t3 = time.time(); cw = np.array(cams_world); dirty = set(state["dirty"]); state["dirty"] = set()
        gw.rebuild_tiles(dirty, points_in_box); t_tiles = time.time() - t3; gw.finalize(walked=cw); world = gw; t_build.append(time.time() - t3); state.update(world=world, last_build=time.time(), since_build=0)
        near = range(len(cw)); state["build_note"] = f"{len(dirty)} tiles in {t_tiles:.1f}s, graph {time.time() - t3 - t_tiles:.1f}s"
        print(f"  kf {k:4d}: ingest {1000 * np.mean(t_ingest[-a.rebuild_every:]):.0f} ms, ownership {1000 * np.mean(t_own[-a.rebuild_every:]):.0f} ms ({nn} neighbours); world of {len(gw.tiles)} tiles: {world.summary()}; rebuilt in {t_build[-1]:.1f}s ({state['build_note']})", flush=True)
        if a.state and a.points_res > 0 and (len(t_build) % a.points_every == 0):
            t4 = time.time(); pos, col = store.pooled_points(near, res=a.points_res); ptmp = str(Path(a.state).with_name("nav_points.tmp.npz")); pfin = str(Path(a.state).with_name("nav_points.npz"))
            np.savez(ptmp, pos=pos, col=col, cam=C.astype(np.float32), n_kf=len(cams_world)); Path(ptmp).replace(pfin); print(f"     points: {len(pos):,} cells of {a.points_res:.2f} m for the viewer in {time.time() - t4:.1f}s", flush=True)
        plan_and_write(C); return world
    def plan_and_write(C):
        """The path from the player's ground to the goal on the current world, and the state file for the viewer."""
        world = state["world"]
        if world is None:
            return
        gp = md / "nav_goal.json"; state["goal_mtime"] = gp.stat().st_mtime if gp.exists() else None
        path = np.zeros((0, 3), np.float32); note = ""; goal = read_goal()
        if state.get("goal_from") is not None:                                                # the driver's live pose: plan from there, not from the last keyframe
            C = np.array(state["goal_from"], np.float64)
        if goal is not None and world.nodes is not None:
            s_ = world.ground_under(C[0], C[2], C[1]); g_ = world.nodes_at(goal[0], goal[1], goal[2] if len(goal) > 2 else goal_height(world, goal), tol=1.0 if len(goal) < 3 else 0.6)
            if not g_ and world.front is not None:
                # a frontier run's centre can lie off the ground (a curved run): the nearest frontier cell within --goal-snap
                # stands in for it, else the nearest cell of the main piece
                xyz = world.xyz(np.arange(world.nodes["n"])); d2 = (xyz[:, 0] - goal[0]) ** 2 + (xyz[:, 2] - goal[1]) ** 2
                for pool in (world.front & world.main, world.main):
                    cand = np.flatnonzero(pool)
                    if len(cand):
                        j = cand[np.argmin(d2[cand])]
                        if d2[j] <= a.goal_snap ** 2:
                            g_ = [int(j)]; goal = [float(xyz[j, 0]), float(xyz[j, 2]), float(xyz[j, 1])]; break
            if s_ is not None and not world.main[s_] and world.main.any():
                # the cell under the player is cut off (an island the wall inflation left): the nearest cell of the main piece
                # within 2 m is the start instead
                xyz = world.xyz(np.arange(world.nodes["n"])); d2 = (xyz[:, 0] - C[0]) ** 2 + (xyz[:, 2] - C[2]) ** 2; d2[~world.main] = 1e9; j = int(np.argmin(d2))
                if d2[j] <= a.start_snap ** 2:
                    s_ = j
            if s_ is None:
                note = "no ground under the player"
            elif not g_:
                note = "the goal is not on known ground"
            else:
                res, info = world.plan((C[0], C[2]), (goal[0], goal[1]), start_h=float(world.nodes["h"][s_]), goal_h=float(world.nodes["h"][g_[0]]))
                if res is None:
                    note = info
                else:
                    path = res.astype(np.float32); dz = np.diff(path[:, 1]); note = f"path {info:.1f} m, climbs {dz[dz > 0].sum():.1f} m"
            print(f"     goal ({goal[0]:.1f}, {goal[1]:.1f}): {note}", flush=True)
        state["path"] = path; state["note"] = note
        if a.state and world.nodes is not None:
            nd = world.nodes; xyz = world.xyz(np.arange(nd["n"])); tmp = a.state + ".tmp.npz"
            np.savez(tmp, cells=xyz.astype(np.float32), main=world.main, front=world.front, cam=C.astype(np.float32), n_kf=len(cams_world), path=path, note=np.array(note),
                     goal=np.array(goal if goal is not None else [], np.float32), runs=np.array([[r["east"], r["north"], r["h"], r["bearing"], r["n"]] for r in world.runs[:20]], np.float32).reshape(-1, 5))
            Path(tmp).replace(a.state)
    def read_goal():
        """maps/<map>/nav_goal.json: {"east":..,"north":..[,"height":..]} written by the map server for the page, or --goal."""
        if a.goal:
            return [float(v) for v in a.goal.split(",")]
        gp = md / "nav_goal.json"
        if not gp.exists():
            return None
        try:
            g = json.loads(gp.read_text()); state["goal_from"] = [float(g["from_east"]), float(g["from_y"]), float(g["from_north"])] if g.get("from_east") is not None else None
            return [float(g["east"]), float(g["north"])] + ([float(g["height"])] if g.get("height") is not None else [])
        except Exception:
            return None
    def goal_height(world, goal):
        """A goal given without a height: the highest ground layer at that spot (or the player's own height when none)."""
        c = world.nodes_at(goal[0], goal[1], 1e9, tol=1e9); return float(world.nodes["h"][c[0]]) if c else 0.0
    def scan_moved(P_now):
        """Keyframes whose pose in burst_poses.npy no longer matches the one they were ingested with (the mapper's rewind
        after a wall): moved in the store, re-owned, their tiles dirtied."""
        n_moved = 0
        for kk in range(min(len(kf_pose), len(P_now))):
            b = kf_burst[kk]
            if b >= len(P_now):
                continue
            q = P_now[b]; old = kf_pose[kk]
            if abs(q[0] - old[0]) > 0.05 or abs(q[2] - old[2]) > 0.05 or abs(q[3] - old[3]) > 0.01:
                C_old = np.array(cams_world[kk]); C = np.array([q[0], cam_h + q[1], q[2]]); R = rot_world_to_cam(float(q[3]), float(q[4]))
                store.move(kk, C, R); cams_world[kk] = C; kf_pose[kk] = np.array(q[:5], np.float64); n_moved += 1
                for Cc in (C_old, C):
                    state["dirty"] |= gw.tiles_in_disc(float(Cc[0]), float(Cc[2]), a.d_max + 0.5)
                state["since_build"] += 1
        if n_moved:
            print(f"     {n_moved} keyframes moved by the mapper: re-owned at their new places", flush=True)
    def scan_refined():
        """Re-derived depths arriving for keyframes already in: a few files checked per call, newest keyframes first."""
        if not (a.prefer_splat and len(store.depth)):
            return
        checked = 0; kk = state.get("scan_at", len(store.depth) - 1)
        while checked < a.scan_per_round and len(store.depth):
            kk = kk - 1 if kk > 0 else len(store.depth) - 1; checked += 1; b = kf_burst[kk]; sp = md / "frames" / f"burst_{b:04d}" / "splat_depth.npz"
            if sp.exists() and sp.stat().st_mtime > replaced_at.get(kk, ingested_at[kk]):
                try:
                    dep, src = metric_depth(md, b, K, W, H, cam_h, P[b], mask, a.d_max, fit_cache, prefer_splat=True)
                    if src == "splat":
                        nn_ = store.replace(kk, dep); replaced_at[kk] = time.time(); Ck = np.array(cams_world[kk]); state["dirty"] |= gw.tiles_in_disc(float(Ck[0]), float(Ck[2]), a.d_max + 0.5); state["since_build"] += 1
                        print(f"     kf {kk}: depth replaced by the re-derived one ({nn_} neighbours)", flush=True)
                except Exception as e:
                    print(f"     kf {kk}: replace failed: {e}", flush=True)
        state["scan_at"] = kk
    if a.tail:
        # beside the live mapper: whatever keyframes exist are taken in order as they appear; the world is rebuilt when
        # enough arrived or enough time passed since the last one
        print(f"tailing {md}: rebuild every {a.rebuild_every} keyframes or {a.rebuild_secs:.0f} s", flush=True); last = None
        while True:
            try:
                P = np.load(md / "burst_poses.npy").astype(np.float64)
            except Exception:
                time.sleep(0.3); continue
            scan_moved(P)
            def settled(b):                                                                   # the keyframe writer saves depth.npz in place: take it once it has stopped changing
                f = md / "frames" / f"burst_{b:04d}" / "depth.npz"
                try:
                    return f.exists() and time.time() - f.stat().st_mtime > 1.0
                except OSError:
                    return False
            new = [b for b in range(len(P)) if b not in state["done"] and settled(b)]
            for b in new:
                try:
                    last = ingest(b, P[b])
                except Exception as e:                                                        # still being written: next round, said once in a while
                    state["done"].discard(b); fails[b] = fails.get(b, 0) + 1
                    if fails[b] in (20, 100):
                        print(f"  burst {b}: {e} ({fails[b]} tries)", flush=True)
                    break
                if len(store.depth) % 10 == 0:
                    scan_refined()
                if state["since_build"] >= a.rebuild_every or time.time() - state["last_build"] >= a.rebuild_secs:
                    rebuild(*last)
            scan_refined()
            if state["since_build"] > 0 and last is not None and time.time() - state["last_build"] >= a.rebuild_secs:
                rebuild(*last)
            elif last is not None and state["world"] is not None:
                gp = md / "nav_goal.json"; mt = gp.stat().st_mtime if gp.exists() else None
                if mt != state.get("goal_mtime"):                                            # a new or cleared goal: plan now, no keyframe needed
                    plan_and_write(last[2])
            if not new:
                time.sleep(0.25)
    for b in range(n):
        if not (md / "frames" / f"burst_{b:04d}" / "depth.npz").exists():
            continue
        k, nn, C = ingest(b, P[b])
        if (k + 1) % a.rebuild_every == 0 or b == n - 1:
            rebuild(k, nn, C)
    print(f"done: {len(store.depth)} keyframes; per keyframe ingest {1000 * np.mean(t_ingest):.0f} ms (p90 {1000 * np.percentile(t_ingest, 90):.0f}), ownership {1000 * np.mean(t_own):.0f} ms (p90 {1000 * np.percentile(t_own, 90):.0f}); rebuilds {np.mean(t_build):.1f}s (max {np.max(t_build):.1f}); depth scale from {srcs}; owned {sum(int(store.owned(k)[0].sum()) for k in range(len(store.depth))):,} of {sum(store.n_px):,} pixels", flush=True)
    if a.dump_ply:
        pts, dh, kf = store.owned_points(range(len(store.depth))); out = Path(a.dump_ply); out.parent.mkdir(parents=True, exist_ok=True)
        hdr = ("ply\nformat binary_little_endian 1.0\n" + f"comment fx {float(K[0, 0]):.3f}\ncomment width {W}\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float up\nproperty ushort kf\nproperty uchar blind\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n")
        vert = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("up", "<f4"), ("kf", "<u2"), ("blind", "u1")])
        vert["x"] = -pts[:, 0]; vert["y"] = pts[:, 1]; vert["z"] = pts[:, 2]; shade = np.clip(((pts[:, 1] - pts[:, 1].min()) / max(1e-6, np.ptp(pts[:, 1]))) * 255, 0, 255).astype(np.uint8); vert["r"] = shade; vert["g"] = 160; vert["b"] = 255 - shade; vert["kf"] = kf
        with open(out, "wb") as fh:
            fh.write(hdr.encode()); fh.write(vert.tobytes())
        cw = np.array(cams_world); json.dump(dict(mirrored_x=True, first=0, pos=[[round(float(-c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)] for c in cw], fwd=[[0, 0, 1]] * len(cw)), open(str(out).replace(".ply", ".cams.json"), "w"), separators=(",", ":"))
        print(f"-> {out} ({len(pts):,} points)", flush=True)
    if a.test:
        full = state["world"]; print(f"whole map: {full.summary()}", flush=True)
        rng = np.random.default_rng(1); nd = full.nodes; low = np.flatnonzero(full.main & (nd["h"] < np.percentile(nd["h"][full.main], 60))); fails = 0; exc = []
        for _ in range(40):
            i0, i1 = rng.choice(low, 2); dist, pred = dijkstra(full.graph, directed=True, indices=int(i0), return_predecessors=True)
            if not np.isfinite(dist[i1]):
                fails += 1; continue
            c = int(i1); hs = []
            while c >= 0:
                hs.append(nd["h"][c]); c = pred[c]
            hs = np.array(hs); exc.append(hs.max() - max(hs[0], hs[-1]))
        exc = np.array(exc); print(f"batch: 40 street-level pairs, {fails} unreachable; rise above both ends median {np.median(exc):.2f} m, p90 {np.percentile(exc, 90):.2f}, max {exc.max():.2f}; routes rising > 2 m: {(exc > 2).sum()}", flush=True)
        for k_, r_ in enumerate(full.runs[:5]):
            print(f"   frontier {k_ + 1}: {r_['n']} cells at east {r_['east']:.1f}, north {r_['north']:.1f}, height {r_['h']:.2f}, look towards {r_['bearing']:.0f} deg", flush=True)
        if a.route:
            s_, g_ = ([float(v) for v in p.split(",")] for p in a.route.split(":")); path, info = full.plan(s_, g_)
            if path is None:
                print(f"route: {info}", flush=True)
            else:
                dz = np.diff(path[:, 1]); print(f"route: {info:.1f} m over {len(path)} steps, climbs {dz[dz > 0].sum():.1f} m, ground {path[:, 1].min():.2f}..{path[:, 1].max():.2f}", flush=True)


if __name__ == "__main__":
    main()
