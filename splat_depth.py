#!/usr/bin/env python3
"""Depth for every keyframe, re-derived from the splat world (the user's procedure, part 1, stage 1 and 2).

Stage 1, rays into the splat.  For each keyframe the splat is rasterised up to each of a set of log-spaced depths
(near plane fixed, far plane stepping out), and the differences between consecutive renders give every pixel's ray
an occlusion-aware profile: per band the opacity it adds after everything in front has taken its share, the colour
of what was added, and its mean depth.  A band is a candidate surface; a band behind an opaque one adds nothing.  The pick among candidates is scored by three things: how much opacity the band
holds, how well its colour matches the pixel in the frame, and how close its depth lies to a monotone remap of the
keyframe's DepthAnything depth.  The remap (piecewise-linear in log depth, non-decreasing) is refitted to the picks
and the picks are redone, three rounds with a tightening prior.  Floaters fail the colour or the ordering test and
lose to the surface behind them; haze has little opacity and loses to anything solid.  The output depth is the
opacity-weighted depth of the picked band and its neighbours where they score alike (a band's own mean depth is
pulled toward the band's centre), with a confidence, beside the plain expected depth of the whole ray.

Stage 2, owners.  Every surface point belongs to the nearest camera among the keyframes in which it is visible
(inside the frame, and that keyframe's own depth agrees it is not hidden).  Distance to a camera is the same number
from every keyframe's perspective, which is what makes the assignment consistent: a footprint built from each
keyframe's own normals was not, and with hundreds of near-equal neighbours every keyframe believed another was
slightly better and most of the surface ended up with no owner.  A 3% margin lets near-ties go to both sides rather
than to neither.  A keyframe keeps only the pixels it owns, so no surface is built twice when the planes are fitted.

Writes <map>/splat_depth/burst_NNNN.npz (depth, conf, owned, ed, zda, remap) at the dataset's resolution, a
validation sheet per keyframe and a movie, and prints the depth agreement between neighbouring keyframes for the
DepthAnything depth, the whole-ray expected depth and the picked depth.

  python3 splat_depth.py --data <dataset dir> --splat <run dir> --map kr5_redo2 --maps-dir /mnt/d/maps --out <sibling map dir>
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_geom as G
import plane_view as PV


def pava(y, w):
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators.  y, w: 1-D arrays."""
    y = list(map(float, y)); w = list(map(float, w)); blocks = []        # (value, weight, count)
    for v, wt in zip(y, w):
        blocks.append([v, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b = blocks.pop(); a = blocks[-1]; tw = a[1] + b[1]
            a[0] = (a[0] * a[1] + b[0] * b[1]) / tw if tw > 0 else 0.5 * (a[0] + b[0]); a[1] = tw; a[2] += b[2]
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--splat", required=True)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="/mnt/d/maps"); ap.add_argument("--out", required=True, help="sibling map dir to write splat_depth/ into")
    ap.add_argument("--bands", type=int, default=60); ap.add_argument("--near", type=float, default=0.35); ap.add_argument("--far", type=float, default=80.0)
    ap.add_argument("--sigma-colour", type=float, default=0.18); ap.add_argument("--sigma-depth", default="0.6,0.35,0.22", help="log-depth prior widths per round")
    ap.add_argument("--min-alpha", type=float, default=0.12, help="a band needs to add this much opacity (after occlusion) to be a candidate")
    ap.add_argument("--min-conf", type=float, default=0.08)
    ap.add_argument("--owner-tol", type=float, default=0.03, help="visibility test: a point is on another keyframe's surface if it lies within this fraction of its depth (plus --owner-abs) of that surface's tangent plane; the plane makes the test blind to depth noise along grazing rays, so it can be tight enough that a tread top 20 cm behind a nosing is not claimed by the camera below that sees only the riser")
    ap.add_argument("--owner-abs", type=float, default=0.04)
    ap.add_argument("--blind-alpha", type=float, default=0.0, help="optional: under the gun/HUD mask a pixel takes the splat's most opaque band if that band holds at least this opacity (0: off; at 0.5 the smear the splat often holds near the camera became junk at knee and head height and cut the kr5 spiral's lower flight)")
    ap.add_argument("--reach", type=float, default=20.0, help="other keyframes considered as owners: cameras within this (m)")
    ap.add_argument("--owner-margin", type=float, default=0.03, help="a keyframe keeps a point unless another camera is closer by more than this fraction")
    ap.add_argument("--owners-only", action="store_true", help="skip stage 1: reuse the depth maps already in --out")
    ap.add_argument("--owner-blur", type=int, default=0, help="average the closest-camera ratio over this window before deciding (0: per pixel; a blur mixes near and far pixels at depth edges)")
    ap.add_argument("--no-sheets-movie", action="store_true")
    ap.add_argument("--sheets", default=None, help="write kf_NNNN.jpg + movie here")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gsplat import rasterization
    dev = "cuda"; data = Path(a.data); md = Path(a.maps_dir) / a.map; out = Path(a.out); (out / "splat_depth").mkdir(parents=True, exist_ok=True)
    D = np.load(data / "dataset.npz"); K0 = torch.tensor(D["K"], dtype=torch.float32, device=dev); W = int(D["width"]); H = int(D["height"])
    views = torch.tensor(D["viewmats"], dtype=torch.float32, device=dev); names = [str(n) for n in D["names"]]; n = len(names) if not a.limit else min(a.limit, len(names))
    cam_h = float(D["cam_h"]); fov = float(D["fov"]) if "fov" in D.files else 103.0
    mask = torch.tensor(cv2.imread(str(data / "mask.png"), 0) > 0, device=dev)
    Z = np.load(Path(a.splat) / "splat.npz"); Gs = [torch.tensor(Z[k], device=dev) for k in ("means", "quats", "scales", "opacities", "colors")]
    # each Gaussian's orientation: the axis of its smallest scale is its normal, and its flatness (1 - smallest / middle
    # scale) says how much of a surface it is.  Rendered through the same band profile as the colour, every picked
    # surface carries the vertical component of the normal of the Gaussians that form it: a floor faces up, a wall
    # sideways, a ceiling down, with no finite differences over a depth map made of flat Gaussian footprints
    qn = F.normalize(Gs[1], dim=-1); qw, qx, qy, qz = qn.unbind(-1)
    Rg = torch.stack([torch.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)], -1),
                      torch.stack([2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)], -1),
                      torch.stack([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], -1)], 1)          # (N,3,3): the columns are the Gaussian's axes
    s_sorted, s_idx = torch.sort(Gs[2], dim=1); g_normal = torch.gather(Rg, 2, s_idx[:, :1, None].expand(-1, 3, 1))[..., 0]; g_flat = (1 - s_sorted[:, 0] / s_sorted[:, 1].clamp(min=1e-9)).clamp(0, 1)
    del Rg, qn, qw, qx, qy, qz
    edges = np.exp(np.linspace(math.log(a.near), math.log(a.far), a.bands + 1)); sig_d = [float(v) for v in a.sigma_depth.split(",")]
    print(f"{n} keyframes, {len(Gs[0]):,} Gaussians, {a.bands} bands {a.near}..{a.far} m", flush=True)
    bursts = [int(nm[3:7]) for nm in names[:n]]
    depth_all = torch.full((n, H, W), float("nan"), device=dev); conf_all = torch.zeros((n, H, W), device=dev); ed_all = torch.full((n, H, W), float("nan"), device=dev); zda_all = torch.full((n, H, W), float("nan"), device=dev)
    up_all = torch.zeros((n, H, W), device=dev); blind_all = torch.zeros((n, H, W), dtype=torch.bool, device=dev)
    t0 = time.time()
    # ---------------- stage 1: rays into the splat ----------------
    for i in range(n):
        if a.owners_only:
            z = np.load(out / "splat_depth" / f"burst_{bursts[i]:04d}.npz")
            depth_all[i] = torch.tensor(z["depth"], device=dev); conf_all[i] = torch.tensor(z["conf"].astype(np.float32), device=dev); ed_all[i] = torch.tensor(z["ed"], device=dev); zda_all[i] = torch.tensor(z["zda"], device=dev)
            if "up" in z.files:
                up_all[i] = torch.tensor(z["up"].astype(np.float32), device=dev)
            if "blind" in z.files:
                blind_all[i] = torch.tensor(z["blind"], device=dev)
            torch.save(dict(remap=(z["remap_x"].tolist(), z["remap_y"].tolist()) if len(z["remap_x"]) else None), out / "splat_depth" / f"remap_{bursts[i]:04d}.pt"); continue
        b = bursts[i]; vm = views[i][None]
        img = torch.tensor(cv2.imread(str(data / "images" / names[i]))[..., ::-1].copy(), device=dev).float() / 255.0
        # DepthAnything depth in metres through the keyframe's own floor calibration (plane_view.View does the fit)
        try:
            view = PV.View(md, b, fov, W, False, cam_h); zda = torch.tensor(G.da_to_metric(view.q, view.a, view.b), device=dev)
        except Exception as e:
            print(f"  kf {b}: no DepthAnything calibration ({e})"); zda = torch.full((H, W), float("nan"), device=dev)
        if zda.shape != (H, W):
            zda = F.interpolate(zda[None, None], size=(H, W), mode="nearest")[0, 0]
        valid = mask & ~torch.isnan(zda)
        # the whole ray's expected depth, for comparison
        full, alpha_full, _ = rasterization(*Gs, vm, K0[None], W, H, packed=False, render_mode="RGB+ED", near_plane=a.near, far_plane=a.far)
        ed_full = torch.where(alpha_full[0, ..., 0] > 0.5, full[0, ..., 3], torch.full_like(full[0, ..., 3], float("nan")))
        # the profile: cumulative renders (near plane fixed, far plane stepping out), differenced per band.  RGB+D gives
        # the colour and depth accumulated with opacity, so differences are each band's own share after occlusion.
        A = torch.zeros((a.bands, H, W), device=dev); Cb = torch.zeros((a.bands, H, W, 3), device=dev); Eb = torch.zeros((a.bands, H, W), device=dev); Fb = torch.zeros((2, a.bands, H, W), device=dev)
        prev_rgb = torch.zeros((H, W, 3), device=dev); prev_d = torch.zeros((H, W), device=dev); prev_al = torch.zeros((H, W), device=dev); prev_f = torch.zeros((H, W, 2), device=dev)
        # the normals oriented towards this camera (a floor seen from above points up, a ceiling seen from below down),
        # rendered as two more colour channels: flatness x vertical component, and flatness
        cam_w = -(views[i][:3, :3].T @ views[i][:3, 3]); sgn = torch.sign(((cam_w[None] - Gs[0]) * g_normal).sum(-1, keepdim=True)); sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        feat = torch.cat([g_flat[:, None] * (g_normal * sgn)[:, 1:2], g_flat[:, None]], 1); Gs5 = Gs[:4] + [torch.cat([Gs[4], feat], 1)]
        for k in range(a.bands):
            r, al, _ = rasterization(*Gs5, vm, K0[None], W, H, packed=False, render_mode="RGB+D", near_plane=a.near, far_plane=float(edges[k + 1]))
            al = al[0, ..., 0]; rgb = r[0, ..., :3]; facc = r[0, ..., 3:5]; dacc = r[0, ..., 5]
            da_ = (al - prev_al).clamp(min=0); A[k] = da_
            Cb[k] = ((rgb - prev_rgb) / da_.clamp(min=1e-3)[..., None]).clamp(0, 1)
            fb = (facc - prev_f) / da_.clamp(min=1e-3)[..., None]; Fb[0, k] = fb[..., 0].clamp(-1, 1); Fb[1, k] = fb[..., 1].clamp(0, 1)
            Eb[k] = torch.where(da_ > 1e-3, ((dacc - prev_d) / da_.clamp(min=1e-3)).clamp(float(edges[k]) * 0.8, float(edges[k + 1]) * 1.25), torch.full_like(al, float(math.sqrt(edges[k] * edges[k + 1]))))
            prev_rgb, prev_d, prev_al, prev_f = rgb, dacc, al, facc
        cmatch = torch.exp(-((Cb - img[None]) ** 2).sum(-1) / (2 * a.sigma_colour ** 2))          # (bands,H,W)
        # under the gun and the HUD the frame says nothing about the world: there the colour cannot vote and the
        # DepthAnything prior is already off (valid needs the mask), so the pick is the splat's own most opaque band,
        # kept only where that band is solid (--blind-alpha).  Those pixels are flagged blind in the output
        cmatch = torch.where(mask[None], cmatch, torch.ones_like(cmatch))
        logE = torch.log(Eb.clamp(min=a.near)); logz = torch.log(zda.clamp(min=a.near))
        remap = None
        for rnd, sd in enumerate(sig_d):
            prior = torch.ones_like(A)
            if remap is not None:
                g = torch.tensor(np.interp(logz.cpu().numpy(), remap[0], remap[1]), device=dev, dtype=torch.float32)
            else:
                g = logz
            pr = torch.exp(-((logE - g[None]) ** 2) / (2 * sd * sd)); prior = torch.where(valid[None], pr, prior)
            score = torch.where(A >= a.min_alpha, A * cmatch * prior, torch.zeros_like(A))
            conf, pick = score.max(0)
            # the depth: opacity-weighted over the picked band and its two neighbours, where their score is comparable,
            # so a surface whose Gaussians straddle a band edge is not pulled toward either band's centre
            zp = torch.zeros((H, W), device=dev); wp = torch.zeros((H, W), device=dev); fu = torch.zeros((H, W), device=dev); ff = torch.zeros((H, W), device=dev)
            for dk in (-1, 0, 1):
                kk = (pick + dk).clamp(0, a.bands - 1); sk = torch.gather(score, 0, kk[None])[0]; ak = torch.gather(A, 0, kk[None])[0]; ek = torch.gather(Eb, 0, kk[None])[0]
                w = torch.where(sk >= 0.3 * conf, ak, torch.zeros_like(ak)); zp = zp + w * torch.log(ek.clamp(min=a.near)); wp = wp + w
                fu = fu + w * torch.gather(Fb[0], 0, kk[None])[0]; ff = ff + w * torch.gather(Fb[1], 0, kk[None])[0]
            zpick = torch.exp(zp / wp.clamp(min=1e-6))
            upk = torch.where(ff > 0.2 * wp, fu / ff.clamp(min=1e-6), torch.zeros_like(ff))                 # the surface's vertical component, where its Gaussians are flat enough to have one
            # refit the monotone remap: binned weighted means of the picked log depth against DepthAnything's, pooled monotone
            ok = valid & (conf > a.min_conf)
            if ok.sum() > 2000:
                x = logz[ok].cpu().numpy(); y = torch.log(zpick[ok]).cpu().numpy(); w = conf[ok].cpu().numpy()
                qs = np.quantile(x, np.linspace(0, 1, 41)); idx = np.clip(np.searchsorted(qs, x, side="right") - 1, 0, 39)
                xs = []; ys = []; ws = []
                for j in range(40):
                    m = idx == j
                    if w[m].sum() > 5:
                        xs.append(np.average(x[m], weights=w[m])); ys.append(np.average(y[m], weights=w[m])); ws.append(w[m].sum())
                if len(xs) >= 4:
                    ys_m = pava(np.array(ys), np.array(ws)); remap = (np.array(xs), ys_m)
        apick = torch.gather(A, 0, pick[None])[0]; keep = torch.where(mask, conf > a.min_conf, (apick >= a.blind_alpha) if a.blind_alpha > 0 else torch.zeros_like(mask))
        depth = torch.where(keep, zpick, torch.full_like(zpick, float("nan"))); blind_all[i] = ~mask & keep
        # fill one-pixel holes from the 3x3 neighbourhood's median (speckle from colour mismatches, not structure)
        for _ in range(2):
            win = F.unfold(torch.log(depth)[None, None], 3, padding=1)[0].T.reshape(H, W, 9)           # NaN pads as 0 -> mark
            win = torch.where(F.unfold(torch.isfinite(depth).float()[None, None], 3, padding=1)[0].T.reshape(H, W, 9) > 0.5, win, torch.full_like(win, float("nan")))
            med = torch.exp(torch.nanmedian(win, dim=-1).values); nvalid = torch.isfinite(win).sum(-1)
            depth = torch.where(torch.isnan(depth) & (nvalid >= 5), med, depth)
        depth_all[i] = depth; conf_all[i] = conf; ed_all[i] = ed_full; zda_all[i] = torch.where(valid, zda, torch.full_like(zda, float("nan"))); up_all[i] = torch.where(torch.isfinite(depth), upk, torch.zeros_like(upk))
        if i % 25 == 0 or i == n - 1:
            moved = torch.isfinite(depth) & torch.isfinite(ed_full); frac_moved = float(((depth[moved] - ed_full[moved]).abs() > 0.2 * ed_full[moved]).float().mean()) if moved.any() else float("nan")
            print(f"  kf {b} ({i + 1}/{n}): picked depth on {100 * float(torch.isfinite(depth).float().mean()):.0f}% of pixels, differs from the whole-ray depth by >20% on {100 * frac_moved:.0f}%; {time.time() - t0:.0f}s", flush=True)
        torch.save(dict(remap=None if remap is None else (remap[0].tolist(), remap[1].tolist())), out / "splat_depth" / f"remap_{b:04d}.pt")
    # ---------------- stage 2: owners ----------------
    print("owners...", flush=True)
    Ki = torch.linalg.inv(K0); vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    rays = torch.stack([uu, vv, torch.ones_like(uu)], -1) @ Ki.T                                           # (H,W,3) camera rays at z=1
    cams = torch.stack([-(views[i, :3, :3].T @ views[i, :3, 3]) for i in range(n)])
    Rcw = torch.stack([views[i, :3, :3].T for i in range(n)])
    owned_all = torch.zeros((n, H, W), dtype=torch.bool, device=dev); foot_own = torch.full((n, H, W), float("nan"), device=dev)
    # every keyframe's surface normals in the world frame (+-2 px stencil, zero where the stencil crosses a depth jump):
    # the visibility test measures a point's distance from the other keyframe's tangent plane, not along its ray
    def normals(dep):
        R = 2; fin_ = torch.isfinite(dep); X = rays * torch.where(fin_, dep, torch.ones_like(dep))[..., None]
        dx = torch.zeros_like(X); dz = torch.zeros_like(X); dx[:, R:-R] = X[:, 2 * R:] - X[:, :-2 * R]; dz[R:-R] = X[2 * R:] - X[:-2 * R]
        nrm = torch.cross(dx, dz, dim=-1); nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ok = fin_.clone(); ok[:, :R] = False; ok[:, -R:] = False; ok[:R] = False; ok[-R:] = False
        for sh in ((0, R), (0, -R), (R, 0), (-R, 0)):
            nb = torch.roll(dep, shifts=sh, dims=(0, 1)); ok &= torch.isfinite(nb) & ((nb - dep).abs() < 0.2 * dep)
        return torch.where(ok[..., None], nrm, torch.zeros_like(nrm))
    nrm_w = torch.zeros((n, H, W, 3), dtype=torch.float16, device=dev)
    for j in range(n):
        nrm_w[j] = (normals(depth_all[j]) @ Rcw[j].T).half()
    for i in range(n):
        dep = depth_all[i]; fin = torch.isfinite(dep)
        if not fin.any():
            continue
        Xc = rays * dep[..., None]; dist_i = Xc.norm(dim=-1)
        Xw = Xc @ Rcw[i].T + cams[i]
        near = torch.nonzero((cams - cams[i]).norm(dim=1) < a.reach).flatten(); near = near[near != i]
        best = dist_i.clone()
        for j in near.tolist():
            Xj = Xw @ views[j, :3, :3].T + views[j, :3, 3]; zj = Xj[..., 2]
            u = Xj[..., 0] / zj.clamp(min=1e-6) * K0[0, 0] + K0[0, 2]; v = Xj[..., 1] / zj.clamp(min=1e-6) * K0[1, 1] + K0[1, 2]
            inside = (zj > a.near) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            ui = u.round().long().clamp(0, W - 1); vi = v.round().long().clamp(0, H - 1)
            dj = depth_all[j][vi, ui]
            # j's surface at that pixel, and the point's distance from its tangent plane (along j's ray where j has no normal)
            Xs = (rays[vi, ui] * dj[..., None]) @ Rcw[j].T + cams[j]; nj = nrm_w[j][vi, ui].float(); has_n = nj.norm(dim=-1) > 0.5
            dev_ = torch.where(has_n, ((Xw - Xs) * nj).sum(-1).abs(), (dj - zj).abs())
            seen = inside & torch.isfinite(dj) & (dev_ < a.owner_tol * zj + a.owner_abs)
            dist_j = (Xw - cams[j]).norm(dim=-1)
            best = torch.where(seen & (dist_j < best), dist_j, best)
        # decide at block scale: the closest-camera ratio averaged over 9x9 windows (NaN-aware)
        def blur(x, k=None):
            k = k or a.owner_blur; v = torch.isfinite(x).float(); xz = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
            num = F.avg_pool2d(xz[None, None], k, 1, k // 2)[0, 0]; den = F.avg_pool2d(v[None, None], k, 1, k // 2)[0, 0]; return num / den.clamp(min=1e-6), den
        ratio = best / dist_i.clamp(min=1e-6)                                                                          # <= 1; 1 where nobody is closer
        if a.owner_blur > 1:
            ratio, _ = blur(torch.where(fin, ratio, torch.full_like(best, float("nan"))))
        owned = fin & (ratio >= 1.0 - a.owner_margin); owned_all[i] = owned; foot_own[i] = dist_i
        if i % 50 == 0 or i == n - 1:
            print(f"  kf {bursts[i]}: owns {100 * float(owned.float().sum() / fin.float().sum().clamp(min=1)):.0f}% of its {int(fin.sum())} depth pixels ({len(near)} neighbours); {time.time() - t0:.0f}s", flush=True)
    # ---------------- agreement between neighbouring keyframes ----------------
    def agreement(dall, label):
        res = []
        for i in range(n):
            for j in (i - 1, i + 1, i - 2, i + 2):
                if j < 0 or j >= n or (cams[i] - cams[j]).norm() > 6.0:
                    continue
                dep = dall[i]; fin = torch.isfinite(dep)
                Xw = (rays * dep[..., None]) @ Rcw[i].T + cams[i]; Xj = Xw @ views[j, :3, :3].T + views[j, :3, 3]; zj = Xj[..., 2]
                u = (Xj[..., 0] / zj.clamp(min=1e-6) * K0[0, 0] + K0[0, 2]).round().long(); v = (Xj[..., 1] / zj.clamp(min=1e-6) * K0[1, 1] + K0[1, 2]).round().long()
                ok = fin & (zj > a.near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                dj = dall[j][v.clamp(0, H - 1), u.clamp(0, W - 1)]; ok = ok & torch.isfinite(dj)
                if ok.sum() > 500:
                    res.append(float(((dj[ok] - zj[ok]).abs() / zj[ok]).median()))
        res = np.array(res); print(f"  {label}: neighbour depth disagreement median {100 * np.median(res):.1f}% (p90 {100 * np.percentile(res, 90):.1f}%) over {len(res)} pairs", flush=True)
    print("agreement between neighbouring keyframes (relative depth difference where one keyframe's pixel lands in the other):")
    agreement(zda_all, "DepthAnything (floor-calibrated)"); agreement(ed_all, "splat, whole-ray expected depth"); agreement(depth_all, "splat, picked depth")
    # ---------------- outputs ----------------
    for i in range(n):
        b = bursts[i]; rm = torch.load(out / "splat_depth" / f"remap_{b:04d}.pt")["remap"]; (out / "splat_depth" / f"remap_{b:04d}.pt").unlink()
        np.savez_compressed(out / "splat_depth" / f"burst_{b:04d}.npz", depth=depth_all[i].cpu().numpy().astype(np.float32), conf=conf_all[i].cpu().numpy().astype(np.float16),
                            owned=owned_all[i].cpu().numpy(), ed=ed_all[i].cpu().numpy().astype(np.float32), zda=zda_all[i].cpu().numpy().astype(np.float32), up=up_all[i].cpu().numpy().astype(np.float16), blind=blind_all[i].cpu().numpy(),
                            remap_x=np.array([] if rm is None else rm[0], np.float32), remap_y=np.array([] if rm is None else rm[1], np.float32))
    if a.sheets:
        sh = Path(a.sheets); sh.mkdir(parents=True, exist_ok=True)
        def colourise(d):
            x = np.log(np.clip(np.nan_to_num(d, nan=a.far), a.near, a.far)); x = (x - math.log(a.near)) / (math.log(a.far) - math.log(a.near))
            im = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~np.isfinite(d)] = 0; return im
        vw = cv2.VideoWriter(str(sh / "splat_depth.raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (2 * W, 2 * H))
        for i in range(n):
            b = bursts[i]; fr = cv2.imread(str(data / "images" / names[i])); dep = depth_all[i].cpu().numpy(); own = owned_all[i].cpu().numpy()
            ov = fr.copy(); ov[own] = (0.45 * ov[own] + 0.55 * np.array([0, 200, 0])).astype(np.uint8); ov[~own & np.isfinite(dep)] = (0.6 * ov[~own & np.isfinite(dep)] + 0.4 * np.array([0, 0, 200])).astype(np.uint8)
            tiles = [fr, colourise(zda_all[i].cpu().numpy()), colourise(ed_all[i].cpu().numpy()), colourise(dep)]
            labels = [f"keyframe {b}", "DepthAnything, floor-calibrated", "splat: whole-ray expected depth", "splat: picked depth (colour + monotone prior)"]
            for t, l in zip(tiles, labels):
                cv2.putText(t, l, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(ov, "owned (green) / seen better elsewhere (red)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            sheet = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])]); vw.write(sheet)
            cv2.imwrite(str(sh / f"kf_{b:04d}.jpg"), np.vstack([sheet, np.hstack([ov, np.zeros_like(ov)])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        vw.release(); print(f"sheets -> {sh}")
    print(f"done in {time.time() - t0:.0f}s -> {out / 'splat_depth'}")


if __name__ == "__main__":
    main()
