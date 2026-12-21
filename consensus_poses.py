#!/usr/bin/env python3
"""Pose refinement by volumetric consensus: move the keyframe poses until the keyframes agree about where the
surfaces are and what colour they have.

Points are sampled on the surfaces each keyframe claims (its depth map, back-projected).  Every point is projected
into the other keyframes that could see it, and each of those views is asked two things, both read from its own
images by differentiable bilinear sampling so the answers have gradients with respect to the poses:
  occupancy  the truncated signed distance between that view's depth along the ray and the point's depth: zero if
             the view puts a surface where the point is, positive if it looked through the point (free space),
             negative if the point is hidden behind its surface (no evidence, dropped past the truncation)
  colour     the difference between that view's colour there and the source view's
The loss is the Huber sum of both over all pairs, plus the odometry's steps as a prior on consecutive poses (as in
fit_poses) and a weak prior on a per-keyframe depth scale, which keeps DepthAnything's scale errors out of the
poses.  Adam over per-keyframe rigid corrections.  Measured before and after by the same terms on a fixed sample,
and independently by fit_energy's landmarks and by wall A's copies when run on kr5.

  python3 consensus_poses.py --data <splat dataset dir> --map kr5_redo2 --iters 1500 --out burst_poses_consensus.npy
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
import torch.nn.functional as F


def so3_exp(r):
    """batched axis-angle (N,3) -> rotation matrices (N,3,3)"""
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp(min=1e-9); k = r / th
    Kx = torch.zeros(r.shape[0], 3, 3, device=r.device)
    Kx[:, 0, 1] = -k[:, 2]; Kx[:, 0, 2] = k[:, 1]; Kx[:, 1, 0] = k[:, 2]; Kx[:, 1, 2] = -k[:, 0]; Kx[:, 2, 0] = -k[:, 1]; Kx[:, 2, 1] = k[:, 0]
    th = th[..., None]
    return torch.eye(3, device=r.device)[None] + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="splat_dataset.py export: images, mask.png, depths.npy, dataset.npz (its viewmats are the starting poses)")
    ap.add_argument("--map", default=None); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--out", default="burst_poses_consensus.npy")
    ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--sources", type=int, default=48); ap.add_argument("--pts", type=int, default=256)
    ap.add_argument("--neighbours", type=int, default=24); ap.add_argument("--reach", type=float, default=15.0); ap.add_argument("--trunc", type=float, default=0.4)
    ap.add_argument("--w-colour", type=float, default=0.3); ap.add_argument("--step-sigma", type=float, default=0.3, help="odometry prior: metres per keyframe step"); ap.add_argument("--rot-sigma-deg", type=float, default=1.0)
    ap.add_argument("--scale-sigma", type=float, default=0.1, help="prior on the per-keyframe log depth scale")
    ap.add_argument("--fix-scale", action="store_true", help="no per-keyframe depth scale")
    ap.add_argument("--grid", action="store_true", help="the user's formulation: points fill space (uniform in a corridor around the path) rather than lying on claimed surfaces; every view that has a point in its frustum votes free / occupied / hidden with soft votes, and the loss is the Bernoulli disagreement of the occupancy votes plus the colour variance among the occupied voters")
    ap.add_argument("--grid-radius", type=float, default=10.0); ap.add_argument("--grid-pts", type=int, default=24000); ap.add_argument("--soft", type=float, default=0.15, help="softness of the votes (m)")
    ap.add_argument("--grid-views", type=int, default=32, help="candidate views per grid point (the nearest cameras)")
    a = ap.parse_args()
    dev = "cuda"; data = Path(a.data); t0 = time.time()
    D = np.load(data / "dataset.npz"); K = torch.tensor(D["K"], dtype=torch.float32, device=dev); W = int(D["width"]); H = int(D["height"])
    views0 = torch.tensor(D["viewmats"], dtype=torch.float32, device=dev); names = list(D["names"]); n = len(names)
    cams0 = torch.tensor(D["cams"], dtype=torch.float32, device=dev)
    mask = torch.tensor(cv2.imread(str(data / "mask.png"), 0) > 0, device=dev)
    imgs = torch.stack([torch.tensor(cv2.imread(str(data / "images" / nm))[..., ::-1].copy(), device=dev).float() / 255.0 for nm in names]).permute(0, 3, 1, 2)   # (n,3,H,W)
    depths = torch.tensor(np.load(data / "depths.npy").astype(np.float32), device=dev)                                                                        # (n,H,W), nan = none
    dvalid = torch.isfinite(depths) & mask[None]
    depths_f = torch.where(dvalid, depths, torch.zeros_like(depths))[:, None]                                                                                   # (n,1,H,W)
    dval_f = dvalid.float()[:, None]
    # neighbours by camera distance
    dist = torch.cdist(cams0, cams0); dist.fill_diagonal_(1e9)
    nbr = torch.topk(dist, k=min(a.neighbours, n - 1), largest=False).indices                                                                                   # (n, J)
    nbr_ok = torch.gather(dist, 1, nbr) < a.reach
    # unknowns: per-keyframe rigid correction (camera frame, left-multiplied) and log depth scale
    rot = torch.zeros(n, 3, device=dev, requires_grad=True); tr = torch.zeros(n, 3, device=dev, requires_grad=True); lsc = torch.zeros(n, device=dev, requires_grad=not a.fix_scale)
    opt = torch.optim.Adam([rot, tr] + ([] if a.fix_scale else [lsc]), lr=a.lr)
    Ki = torch.linalg.inv(K); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    def viewmats():
        R = so3_exp(rot); M = views0.clone()
        Rv = R @ views0[:, :3, :3]; tv = (R @ views0[:, :3, 3:4])[..., 0] + tr
        M = torch.cat([torch.cat([Rv, tv[..., None]], 2), views0[:, 3:4]], 1)
        return M
    def sample(img, uv):
        """bilinear sample img (C,H,W) at pixel coords uv (P,2) -> (P,C)"""
        g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
        return F.grid_sample(img[None], g, mode="bilinear", align_corners=True)[0, :, 0].T
    rng = np.random.default_rng(0)
    # a fixed evaluation sample: the same source pixels every time, for before/after numbers
    def draw(k, P):
        ys, xs = torch.nonzero(dvalid[k], as_tuple=True)
        if len(ys) < P:
            return None
        sel = torch.tensor(rng.choice(len(ys), P, replace=False), device=dev)
        return xs[sel].float(), ys[sel].float()
    eval_src = [(k, draw(k, 400)) for k in range(0, n, 5)]
    def terms(k_list, px_list, M, sc, detail=False):
        occ_tot = 0.0; col_tot = 0.0; n_occ = 0; n_col = 0
        for k, px in zip(k_list, px_list):
            if px is None:
                continue
            xs, ys = px; P = len(xs)
            d_k = sample(depths_f[k], torch.stack([xs, ys], 1))[:, 0] * sc[k]                                   # the source's own depth (its scale applied)
            rays = torch.stack([xs, ys, torch.ones_like(xs)], 1) @ Ki.T
            Xc = rays * d_k[:, None]
            Mk = M[k]; Rk = Mk[:3, :3]; Xw = (Xc - Mk[:3, 3]) @ Rk                                              # camera -> world (R^T applied as right-multiply)
            c_k = sample(imgs[k], torch.stack([xs, ys], 1))
            js = nbr[k][nbr_ok[k]]
            if len(js) == 0:
                continue
            Mj = M[js]                                                                                            # (J,4,4)
            Xj = torch.einsum("jab,pb->jpa", Mj[:, :3, :3], Xw) + Mj[:, :3, 3][:, None]                          # (J,P,3)
            z = Xj[..., 2]; ok = z > 0.3
            u = Xj[..., 0] / torch.where(ok, z, torch.ones_like(z)) * fx + cx; v = Xj[..., 1] / torch.where(ok, z, torch.ones_like(z)) * fy + cy
            ok = ok & (u > 1) & (u < W - 2) & (v > 1) & (v < H - 2)
            grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[:, None]                            # (J,1,P,2)
            dj = F.grid_sample(depths_f[js], grid, mode="bilinear", align_corners=True)[:, 0, 0] * sc[js][:, None] # (J,P)
            vj = F.grid_sample(dval_f[js], grid, mode="bilinear", align_corners=True)[:, 0, 0] > 0.99
            s = dj - z                                                                                            # + : j looked through the point; 0 : agrees; - : hidden
            keep = ok & vj & (s > -a.trunc)
            if keep.sum() < 4:
                continue
            st = s.clamp(max=a.trunc)[keep]
            occ_tot = occ_tot + F.huber_loss(st, torch.zeros_like(st), delta=0.1, reduction="sum"); n_occ += int(keep.sum())
            near = keep & (s.abs() < 0.5 * a.trunc)
            if near.sum() >= 4:
                cj = F.grid_sample(imgs[js], grid, mode="bilinear", align_corners=True)[:, :, 0].permute(0, 2, 1)  # (J,P,3)
                dc = (cj - c_k[None]).abs().sum(-1)[near]
                col_tot = col_tot + F.huber_loss(dc, torch.zeros_like(dc), delta=0.2, reduction="sum"); n_col += int(near.sum())
        return occ_tot, col_tot, n_occ, n_col
    def grid_terms(X, M, sc, n_views=None):
        n_views = n_views or a.grid_views
        """X: (P,3) world points.  For each point, the views whose cameras are within reach and that see it vote."""
        P_ = len(X)
        # candidate views per point: the n_views cameras nearest to it
        dcam = torch.cdist(X, cams0); cand = torch.topk(dcam, k=min(n_views, n), largest=False).indices           # (P,J)
        J = cand.shape[1]
        Mv = M[cand]                                                                                              # (P,J,4,4)
        Xc = torch.einsum("pjab,pb->pja", Mv[:, :, :3, :3], X) + Mv[:, :, :3, 3]                                 # (P,J,3)
        z = Xc[..., 2]; ok = (z > 0.3) & (torch.gather(dcam, 1, cand) < a.reach)
        u = Xc[..., 0] / torch.where(ok, z, torch.ones_like(z)) * fx + cx; v = Xc[..., 1] / torch.where(ok, z, torch.ones_like(z)) * fy + cy
        ok = ok & (u > 1) & (u < W - 2) & (v > 1) & (v < H - 2)
        # sample each view's depth, validity and colour at the landing pixels: group by view to use grid_sample per view
        dj = torch.zeros(P_, J, device=dev); vj = torch.zeros(P_, J, device=dev); cj = torch.zeros(P_, J, 3, device=dev)
        flat_view = cand.reshape(-1); flat_u = u.reshape(-1); flat_v = v.reshape(-1); flat_ok = ok.reshape(-1)
        for view in torch.unique(flat_view[flat_ok]).tolist():
            m = (flat_view == view) & flat_ok
            uv = torch.stack([flat_u[m], flat_v[m]], 1); g = torch.stack([uv[:, 0] / (W - 1) * 2 - 1, uv[:, 1] / (H - 1) * 2 - 1], -1)[None, None]
            d_ = F.grid_sample(depths_f[view][None], g, mode="bilinear", align_corners=True)[0, 0, 0] * sc[view]
            v_ = F.grid_sample(dval_f[view][None], g, mode="bilinear", align_corners=True)[0, 0, 0]
            c_ = F.grid_sample(imgs[view][None], g, mode="bilinear", align_corners=True)[0, :, 0].T
            idx = torch.nonzero(m, as_tuple=True)[0]
            dj.view(-1)[idx] = d_; vj.view(-1)[idx] = v_; cj.view(-1, 3)[idx] = c_
        voter = ok & (vj > 0.99)
        s = dj - z                                                                                                 # + : the view's surface lies beyond the point (free), 0 : at it, - : hidden
        occ = torch.exp(-(s / a.soft) ** 2)                                                                       # soft occupied vote
        free = torch.sigmoid((s - a.trunc) / a.soft)                                                              # soft free vote
        hidden = torch.sigmoid((-s - a.trunc) / a.soft)                                                           # no vote
        w = voter.float() * (1 - hidden)
        votes = w.sum(1); p_occ = (w * occ).sum(1) / votes.clamp(min=1e-6)
        has = votes >= 2.0
        dis_occ = (p_occ * (1 - p_occ))[has].sum()                                                                # Bernoulli disagreement per point
        wo = w * occ; wsum = wo.sum(1, keepdim=True).clamp(min=1e-6); mean_c = (wo[..., None] * cj).sum(1, keepdim=True) / wsum[..., None]
        var_c = (wo[..., None] * (cj - mean_c) ** 2).sum((1, 2)) / wsum[:, 0]
        dis_col = var_c[has & (wo.sum(1) >= 1.5)].sum()
        return dis_occ, dis_col, int(has.sum()), int((has & (wo.sum(1) >= 1.5)).sum())
    corridor = None
    if a.grid:
        lo_c = cams0.min(0).values - torch.tensor([a.grid_radius, 2.0, a.grid_radius], device=dev); hi_c = cams0.max(0).values + torch.tensor([a.grid_radius, 8.0, a.grid_radius], device=dev)
        def draw_grid(P_):
            X = lo_c + torch.rand(P_ * 3, 3, device=dev) * (hi_c - lo_c)
            d = torch.cdist(X, cams0).min(1).values; return X[d < a.grid_radius][:P_]
        eval_grid = draw_grid(60000)
    def prior(sc):
        dt = tr[1:] - tr[:-1]; dr = rot[1:] - rot[:-1]
        return (dt ** 2).sum() / a.step_sigma ** 2 + (dr ** 2).sum() / math.radians(a.rot_sigma_deg) ** 2 + (torch.log(sc) ** 2).sum() / a.scale_sigma ** 2 + (tr[0] ** 2).sum() * 1e4 + (rot[0] ** 2).sum() * 1e4
    def evaluate(tag):
        with torch.no_grad():
            M = viewmats(); sc = torch.exp(lsc)
            if a.grid:
                o, c, no, nc = grid_terms(eval_grid, M, sc)
            else:
                o, c, no, nc = terms([k for k, _ in eval_src], [p for _, p in eval_src], M, sc)
            print(f"  {tag}: occupancy disagreement {float(o) / max(no, 1):.4f} per pair ({no:,} pairs), colour disagreement {float(c) / max(nc, 1):.4f} ({nc:,}); pose moves: translation median {float(tr.norm(dim=1).median()):.2f} m max {float(tr.norm(dim=1).max()):.2f}, rotation median {math.degrees(float(rot.norm(dim=1).median())):.2f} deg; depth scale p10/p90 {float(sc.quantile(0.1)):.3f}/{float(sc.quantile(0.9)):.3f}", flush=True)
    evaluate("before")
    for it in range(a.iters):
        ks = rng.choice(n, a.sources, replace=False).tolist(); pxs = [draw(k, a.pts) for k in ks]
        M = viewmats(); sc = torch.exp(lsc)
        if a.grid:
            o, c, no, nc = grid_terms(draw_grid(a.grid_pts), M, sc)
        else:
            o, c, no, nc = terms(ks, pxs, M, sc)
        loss = o / max(no, 1) + a.w_colour * c / max(nc, 1) + 1e-4 * prior(sc) / n
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (it + 1) % 250 == 0 or it == 0:
            print(f"  iter {it + 1}: loss {float(loss):.4f} (occupancy {float(o) / max(no, 1):.4f}, colour {float(c) / max(nc, 1):.4f}), {time.time() - t0:.0f}s", flush=True)
    evaluate("after")
    # poses out: the corrected world-to-camera matrices back to (x, y_floor, z, yaw, pitch) via the map's pose convention
    with torch.no_grad():
        M = viewmats().cpu().numpy(); sc = torch.exp(lsc).cpu().numpy()
    np.savez(data / "consensus_result.npz", viewmats=M, depth_scale=sc, rot=rot.detach().cpu().numpy(), trans=tr.detach().cpu().numpy())
    if a.map:
        import sys; sys.path.insert(0, "/home/remy/overslam"); import plane_model as PM
        md = Path(a.maps_dir) / a.map; P = np.load(md / "burst_poses.npy").copy(); cam_h = float(D["cam_h"])
        for i, nm in enumerate(names):
            b = int(str(nm)[3:7]); Rwc = M[i, :3, :3]; C = -Rwc.T @ M[i, :3, 3]; Rcw = Rwc.T
            # yaw/pitch from the camera's forward axis (third column of Rcw) in the world: x east, y up, z north
            fwd = Rcw[:, 2]; yaw = math.atan2(fwd[0], fwd[2]); pitch = math.asin(np.clip(fwd[1], -1, 1))
            P[b, 0] = C[0]; P[b, 1] = C[1] - cam_h; P[b, 2] = C[2]; P[b, 3] = yaw; P[b, 4] = pitch
        np.save(md / a.out, P); print(f"-> {md / a.out}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
