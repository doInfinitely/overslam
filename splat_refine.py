"""splat_refine: part 2 of the splat procedure, in miniature and on the fly.

A small Gaussian splat is trained continuously on the keyframes the live mapper writes, a time budget per keyframe
(--iters-per-kf) on the recent ones (--active), seeded from each new keyframe's DepthAnything points where the model
does not yet explain the view, supervised by the frame's colours and, within --depth-trust metres where its floor
calibration holds, by DepthAnything.  Gaussians farther than --keep-radius from the player are dropped; the picked
depths persist in the files, the model only needs to be right around the player.

Every --pick-every keyframes, the keyframes that have had --pick-lag keyframes of training get their depth
re-derived from the splat with the band pick of splat_depth.py (cumulative far-plane renders differenced into an
occlusion-aware profile; the band scored by opacity, colour match and a loose DepthAnything prior) and written to
frames/burst_NNNN/splat_depth.npz, which nav_live.py --prefer-splat takes instead of DepthAnything.

--replay runs a finished map; --tail follows a growing one.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import _update_param_with_optimizer, remove as gs_remove

import carto_geom as G
from nav_live import metric_depth
from splat_train import ssim
from stereo_points import rot_world_to_cam


class Refiner:
    def __init__(self, a, md, K_full, W_full, H_full, cam_h, mask_full, dev):
        self.a = a; self.md = md; self.dev = dev; self.cam_h = cam_h
        self.Wt, self.Ht = a.train_width, int(round(a.train_width * 9 / 16)); self.Wp, self.Hp = W_full, H_full
        self.Kt = torch.tensor(K_full * np.array([[self.Wt / W_full], [self.Ht / H_full], [1]]), dtype=torch.float32, device=dev); self.Kp = torch.tensor(K_full, dtype=torch.float32, device=dev)
        self.mask_t = torch.tensor(cv2.resize(mask_full.astype(np.uint8), (self.Wt, self.Ht), interpolation=cv2.INTER_NEAREST) == 0, device=dev)   # True = usable
        self.mask_p = torch.tensor(~mask_full, device=dev)
        Ki = np.linalg.inv(self.Kt.cpu().numpy()); vv, uu = np.mgrid[0:self.Ht, 0:self.Wt]; self.rays_t = torch.tensor((np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T).astype(np.float32), device=dev)
        self.kf = []                       # dicts: view (4x4), C, img_t, dep_t (DA metric, trust-limited), img_p (u8), dep_p (f16 cpu), burst, it_added
        self.params = None; self.opts = None; self.strategy = None; self.state = None; self.step = 0; self.rng = np.random.default_rng(0)
        self.fit_cache = {}; self.t_train = 0.0; self.t_pick = 0.0; self.n_picked = 0

    # ---- keyframes
    def add_keyframe(self, b, pose, mask_full):
        a = self.a; C = np.array([pose[0], self.cam_h + pose[1], pose[2]]); R = rot_world_to_cam(float(pose[3]), float(pose[4]))
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ C; view = torch.tensor(M, dtype=torch.float32, device=self.dev)
        img = cv2.imread(str(self.md / "frames" / f"burst_{b:04d}" / "f00.jpg"))
        img_p = cv2.resize(img, (self.Wp, self.Hp), interpolation=cv2.INTER_AREA)[..., ::-1].copy(); img_t = cv2.resize(img_p, (self.Wt, self.Ht), interpolation=cv2.INTER_AREA)
        dep_p, _ = metric_depth(self.md, b, self.Kp.cpu().numpy(), self.Wp, self.Hp, self.cam_h, pose, mask_full, 40.0, self.fit_cache)
        dep_t = cv2.resize(dep_p, (self.Wt, self.Ht), interpolation=cv2.INTER_NEAREST)
        rec = dict(burst=b, view=view, C=torch.tensor(C, dtype=torch.float32, device=self.dev), img_t=torch.tensor(img_t, device=self.dev).float() / 255.0,
                   dep_t=torch.tensor(np.where(dep_t <= a.depth_trust, dep_t, np.nan), dtype=torch.float32, device=self.dev), img_p=torch.tensor(img_p, device=self.dev),
                   dep_p=dep_p.astype(np.float16), it_added=self.step, picked=False)
        self.kf.append(rec); self._seed(rec); return len(self.kf) - 1

    def _seed(self, rec):
        """New Gaussians from the keyframe's DepthAnything points where the model does not yet explain the view."""
        a = self.a; dep = rec["dep_t"]; s = a.seed_stride
        ok = torch.isfinite(dep) & self.mask_t & (dep <= a.seed_max); ok[::s, :] &= True; sub = torch.zeros_like(ok); sub[::s, ::s] = True; ok &= sub
        if self.params is not None and len(self.params["means"]):
            with torch.no_grad():
                img, alpha, _ = self._render(rec["view"], self.Kt, self.Wt, self.Ht, "RGB+ED")
            img = img[0]; alpha = alpha[0]; explained = (alpha[..., 0] > 0.6) & ((img[..., 3] - dep).abs() < 0.2 * dep); ok &= ~explained
        n = int(ok.sum())
        if n == 0:
            return
        Xc = self.rays_t[ok] * dep[ok][:, None]; Rcw = rec["view"][:3, :3].T; pts = Xc @ Rcw.T + rec["C"]
        f = float(self.Kt[0, 0]); sc = (dep[ok] / f * 2.0).clamp(min=0.03, max=0.4); cols = rec["img_t"][ok]
        new = dict(means=pts, scales=torch.log(sc)[:, None].repeat(1, 3), quats=torch.tensor([1.0, 0, 0, 0], device=self.dev).repeat(n, 1),
                   opacities=torch.logit(torch.full((n,), 0.1, device=self.dev)), colors=torch.logit(cols.clamp(0.01, 0.99)))
        if self.params is None:
            self.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in new.items()}).to(self.dev)
            lr = dict(means=1.6e-4 * 20.0, scales=5e-3, quats=1e-3, opacities=5e-2, colors=2.5e-3)
            self.opts = {k: torch.optim.Adam([v], lr=lr[k], eps=1e-15) for k, v in self.params.items()}
            self.strategy = DefaultStrategy(verbose=False, refine_start_iter=200, refine_stop_iter=10 ** 9, reset_every=10 ** 9, refine_every=100, prune_opa=0.01,
                                            grow_grad2d=a.grow_grad2d, grow_scale3d=0.01, prune_scale3d=0.2)
            self.strategy.check_sanity(self.params, self.opts); self.state = self.strategy.initialize_state(scene_scale=20.0)
        else:
            def param_fn(name, p):
                return torch.nn.Parameter(torch.cat([p, new[name]]))
            def optimizer_fn(key, v):
                return torch.cat([v, torch.zeros((n,) + tuple(v.shape[1:]), device=v.device, dtype=v.dtype)])
            _update_param_with_optimizer(param_fn, optimizer_fn, self.params, self.opts)
            for k, v in self.state.items():
                if isinstance(v, torch.Tensor):
                    self.state[k] = torch.cat([v, torch.zeros((n,) + tuple(v.shape[1:]), device=v.device, dtype=v.dtype)])

    def _render(self, view, K, W, H, mode="RGB", near=0.3, far=80.0):
        p = self.params
        return rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), torch.sigmoid(p["opacities"]), torch.sigmoid(p["colors"]),
                             view[None], K[None], W, H, packed=False, absgrad=False, render_mode=mode, near_plane=near, far_plane=far)

    # ---- training
    def train(self, iters):
        a = self.a; t0 = time.time(); n = len(self.kf)
        if self.params is None or n == 0:
            return
        recent = max(1, min(a.recent, n)); active = max(1, min(a.active, n))
        for _ in range(iters):
            i = n - 1 - int(self.rng.integers(recent)) if self.rng.random() < 0.7 else n - 1 - int(self.rng.integers(active))
            rec = self.kf[i]; img, alpha, info = self._render(rec["view"], self.Kt, self.Wt, self.Ht, "RGB+ED")
            img = img[0]; alpha = alpha[0]; self.strategy.step_pre_backward(self.params, self.opts, self.state, self.step, info)
            rgb = img[..., :3]; m = self.mask_t[..., None].float(); gt = rec["img_t"]
            l1 = (torch.abs(rgb - gt) * m).sum() / (m.sum() * 3); ls = 1.0 - ssim(rgb * m, gt * m); loss = 0.8 * l1 + 0.2 * ls
            dz = rec["dep_t"]; ok = torch.isfinite(dz) & self.mask_t & (alpha[..., 0] > 0.5) & (img[..., 3] > 0.3)
            if ok.sum() > 500:
                loss = loss + a.depth_weight * torch.abs(torch.log(img[..., 3][ok]) - torch.log(dz[ok])).mean()
            loss.backward(); self.strategy.step_post_backward(self.params, self.opts, self.state, self.step, info, packed=False)
            for o in self.opts.values():
                o.step(); o.zero_grad(set_to_none=True)
            self.step += 1
        self.t_train += time.time() - t0

    def trim(self, C_now):
        """Drop Gaussians far from the player, and the faintest beyond the cap."""
        a = self.a; p = self.params
        if p is None:
            return
        with torch.no_grad():
            d = (p["means"] - torch.tensor(C_now, dtype=torch.float32, device=self.dev)).norm(dim=1); far = d > a.keep_radius
            n = len(d)
            if n - int(far.sum()) > a.max_gauss:
                op = torch.sigmoid(p["opacities"]); thr = torch.quantile(op[~far], 1.0 - a.max_gauss / max(1, n - int(far.sum()))); far |= op < thr
            if far.any():
                gs_remove(self.params, self.opts, self.state, far)

    # ---- the pick
    @torch.no_grad()
    def pick(self, rec):
        a = self.a; W, H = self.Wp, self.Hp; dev = self.dev; B = a.bands; edges = np.exp(np.linspace(math.log(a.near), math.log(a.far), B + 1))
        img = rec["img_p"].float() / 255.0; zda = torch.tensor(rec["dep_p"].astype(np.float32), device=dev); valid = torch.isfinite(zda) & self.mask_p
        A = torch.zeros((B, H, W), device=dev); Cb = torch.zeros((B, H, W, 3), device=dev); Eb = torch.zeros((B, H, W), device=dev)
        prev_rgb = torch.zeros((H, W, 3), device=dev); prev_d = torch.zeros((H, W), device=dev); prev_al = torch.zeros((H, W), device=dev)
        for k in range(B):
            r, al, _ = self._render(rec["view"], self.Kp, W, H, "RGB+D", near=a.near, far=float(edges[k + 1])); al = al[0, ..., 0]; rgb = r[0, ..., :3]; dacc = r[0, ..., 3]
            da_ = (al - prev_al).clamp(min=0); A[k] = da_; Cb[k] = ((rgb - prev_rgb) / da_.clamp(min=1e-3)[..., None]).clamp(0, 1)
            Eb[k] = torch.where(da_ > 1e-3, ((dacc - prev_d) / da_.clamp(min=1e-3)).clamp(float(edges[k]) * 0.8, float(edges[k + 1]) * 1.25), torch.full_like(al, float(math.sqrt(edges[k] * edges[k + 1]))))
            prev_rgb, prev_d, prev_al = rgb, dacc, al
        cmatch = torch.exp(-((Cb - img[None]) ** 2).sum(-1) / (2 * a.sigma_colour ** 2)); logE = torch.log(Eb.clamp(min=a.near))
        prior = torch.where(valid[None], torch.exp(-((logE - torch.log(zda.clamp(min=a.near))[None]) ** 2) / (2 * a.sigma_depth ** 2)), torch.ones_like(A))
        score = torch.where(A >= a.min_alpha, A * cmatch * prior, torch.zeros_like(A)); conf, pk = score.max(0)
        zp = torch.zeros((H, W), device=dev); wp = torch.zeros((H, W), device=dev)
        for dk in (-1, 0, 1):
            kk = (pk + dk).clamp(0, B - 1); sk = torch.gather(score, 0, kk[None])[0]; ak = torch.gather(A, 0, kk[None])[0]; ek = torch.gather(Eb, 0, kk[None])[0]
            w = torch.where(sk >= 0.3 * conf, ak, torch.zeros_like(ak)); zp = zp + w * torch.log(ek.clamp(min=a.near)); wp = wp + w
        depth = torch.where((conf > a.min_conf) & self.mask_p, torch.exp(zp / wp.clamp(min=1e-6)), torch.full_like(zp, float("nan")))
        for _ in range(2):                                                                        # one-pixel holes from the 3x3 median
            win = F.unfold(torch.log(depth)[None, None], 3, padding=1)[0].T.reshape(H, W, 9); has = F.unfold(torch.isfinite(depth).float()[None, None], 3, padding=1)[0].T.reshape(H, W, 9) > 0.5
            win = torch.where(has, win, torch.full_like(win, float("nan"))); med = torch.exp(torch.nanmedian(win, dim=-1).values); nv = torch.isfinite(win).sum(-1)
            depth = torch.where(torch.isnan(depth) & (nv >= 5) & self.mask_p, med, depth)
        return depth, conf

    def pick_due(self, force_all=False):
        a = self.a; t0 = time.time(); n = len(self.kf); done = 0
        for i, rec in enumerate(self.kf):
            if rec["picked"] or (not force_all and n - 1 - i < a.pick_lag):
                continue
            depth, conf = self.pick(rec); out = self.md / "frames" / f"burst_{rec['burst']:04d}" / "splat_depth.npz"; tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, depth=depth.cpu().numpy().astype(np.float16), conf=conf.cpu().numpy().astype(np.float16)); tmp.replace(out); rec["picked"] = True; done += 1
            rec["img_p"] = None                                                                      # the full-size frame is no longer needed
        self.t_pick += time.time() - t0; self.n_picked += done; return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True); ap.add_argument("--maps-dir", default="maps"); ap.add_argument("--fov", type=float, default=103.0); ap.add_argument("--cam-h", type=float, default=None)
    ap.add_argument("--width", type=int, default=640, help="width of the picked depth (the live planner's working width)")
    ap.add_argument("--train-width", type=int, default=320, help="training render width")
    ap.add_argument("--iters-per-kf", type=int, default=60); ap.add_argument("--warm", type=int, default=200, help="extra iterations on the first keyframe")
    ap.add_argument("--recent", type=int, default=20, help="70% of the training views come from the last this many keyframes"); ap.add_argument("--active", type=int, default=80)
    ap.add_argument("--depth-weight", type=float, default=0.3); ap.add_argument("--depth-trust", type=float, default=8.0, help="DepthAnything supervises only within this distance (m)")
    ap.add_argument("--seed-stride", type=int, default=2); ap.add_argument("--seed-max", type=float, default=10.0, help="seed Gaussians from DepthAnything points within this distance (m)")
    ap.add_argument("--grow-grad2d", type=float, default=0.0002); ap.add_argument("--max-gauss", type=int, default=800_000); ap.add_argument("--keep-radius", type=float, default=35.0)
    ap.add_argument("--pick-every", type=int, default=10); ap.add_argument("--pick-lag", type=int, default=15, help="a keyframe's depth is picked once this many later keyframes have arrived")
    ap.add_argument("--bands", type=int, default=24); ap.add_argument("--near", type=float, default=0.4); ap.add_argument("--far", type=float, default=25.0)
    ap.add_argument("--sigma-colour", type=float, default=0.18); ap.add_argument("--sigma-depth", type=float, default=0.5, help="log-depth width of the DepthAnything prior in the pick")
    ap.add_argument("--min-alpha", type=float, default=0.12); ap.add_argument("--min-conf", type=float, default=0.08)
    ap.add_argument("--replay", action="store_true"); ap.add_argument("--tail", action="store_true"); ap.add_argument("--max-kf", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    md = Path(a.maps_dir) / a.map; cam_h = a.cam_h if a.cam_h is not None else G.camera_height(md); W = a.width; H = int(round(W * 9 / 16)); K = G.intrinsics(G.focal_from_fov(a.fov, W), W, H)
    masks = G.load_screen_masks(md / "masks.npz", (H, W)); mask = masks["any"] if masks is not None else np.zeros((H, W), bool)
    R = Refiner(a, md, K, W, H, cam_h, mask, a.device); done = set(); t0 = time.time(); last_report = 0
    print(f"{a.map}: refining at {a.train_width} px, picking at {W} px, {a.iters_per_kf} iterations per keyframe on the last {a.active} (70% on the last {a.recent}), device {a.device}", flush=True)
    while True:
        try:
            P = np.load(md / "burst_poses.npy").astype(np.float64)
        except Exception:
            time.sleep(0.3); continue
        n = len(P) if a.max_kf is None else min(len(P), a.max_kf)
        new = [b for b in range(n) if b not in done and (md / "frames" / f"burst_{b:04d}" / "depth.npz").exists() and (md / "frames" / f"burst_{b:04d}" / "f00.jpg").exists()]
        for b in new:
            k = R.add_keyframe(b, P[b], mask); done.add(b); R.train(a.iters_per_kf + (a.warm if k == 0 else 0)); R.trim(R.kf[-1]["C"].cpu().numpy())
            if (k + 1) % a.pick_every == 0:
                R.pick_due()
            if k - last_report >= 25:
                last_report = k; print(f"  kf {k:4d}: {len(R.params['means']):,} Gaussians, step {R.step:,}; training {R.t_train / (k + 1) * 1000:.0f} ms per keyframe, picks {R.n_picked} ({R.t_pick / max(1, R.n_picked) * 1000:.0f} ms each); {time.time() - t0:.0f}s", flush=True)
        if not a.tail:
            if new:
                continue
            R.pick_due(force_all=True)
            print(f"done: {len(R.kf)} keyframes, {len(R.params['means']):,} Gaussians, {R.step:,} steps; training {R.t_train:.0f}s, picks {R.n_picked} in {R.t_pick:.0f}s; {time.time() - t0:.0f}s total", flush=True); break
        if not new:
            R.train(a.iters_per_kf); R.pick_due(); time.sleep(0.05)                           # idle: keep polishing the recent views


if __name__ == "__main__":
    main()
