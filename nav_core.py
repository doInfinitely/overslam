"""nav_core: the ground model and planner of slice_view.py as a library, for the live pipeline.

Input: owned points in the map frame (east, up, north) with, per point, how high its owning camera stood above
it.  Output: walkable ground cells (a column of 25 cm voxels may hold several, a street under a bridge and the
bridge), the step graph between them, the frontier (ground that stops without a wall or a drop) and paths.

Ground is judged per column on slabs, runs of vertically adjacent occupied voxels, scored on their dominant 30 cm
band: a slab is ground unless its band holds too small a share of its points (a wall), a solid voxel sits between
0.5 m and the traveller's height above the band (covered), occupied voxels sit just above and just below the slab
(sandwiched, a wall face), or too few of the band's points were seen from above (the top of a surface is invisible
from below).  The capture's own path is walked ground.  Same rules and defaults as slice_view.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


@dataclass
class NavParams:
    voxel: float = 0.25
    agent_h: float = 1.3
    solid: int = 12            # points in a voxel that block the traveller's line
    ground_solid: int = 3      # points a slab needs to be ground
    min_conc: float = 0.5      # share of a slab's points its dominant 30 cm band must hold
    seen_above: float = 0.1    # a point was seen from above if its owner stood this far over it (m)
    above_share: float = 0.25  # share of the band's points (and 5 of them) seen from above
    max_climb: float = 0.22    # per cell of stride
    max_drop: float = 3.0
    stride: int = 2
    fill: float = 1.0          # empty columns within this radius take the nearest column's layers
    body: float = 0.4          # the traveller's half-width: ground within it of a wall is not walkable (0.5 cost a third more cells on kr6)
    frontier_min: int = 6


class GroundWorld:
    """Ground cells, graph and frontier for a set of owned points; everything in grid coordinates with an origin."""

    def __init__(self, P: np.ndarray, dh: np.ndarray | None, params: NavParams, walked: np.ndarray | None = None, graph: bool = True):
        """P: (N,3) east, up, north.  dh: (N,) owner height above each point (None: the seen-from-above test is off).
        walked: (M,3) camera positions along the capture, in order (their floor is agent_h below).  graph=False: ground only."""
        a = self.p = params; v = a.voxel; self.n_points = len(P)
        self.nodes = None; self.graph = None; self.front = None; self.runs = []; self.main = None; self.stats = {}
        if len(P) == 0:
            return
        east, y, north = P[:, 0], P[:, 1], P[:, 2]
        vx = np.floor(east / v).astype(np.int64); vy = np.floor(y / v).astype(np.int64); vz = np.floor(north / v).astype(np.int64)
        self.cx0 = int(vx.min()); self.cz0 = int(vz.min()); self.vy0 = int(vy.min())
        ncx = int(vx.max()) - self.cx0 + 1; ncz = int(vz.max()) - self.cz0 + 1; k = int(math.ceil(a.agent_h / v)) + 1
        nz = int(vy.max()) - self.vy0 + 1 + k; self.ncx, self.ncz, self.nz = ncx, ncz, nz
        pc = vx - self.cx0; pr = vz - self.cz0; pz = vy - self.vy0
        # ---- the count grid
        Cn = np.zeros((nz, ncz, ncx), np.int32); np.add.at(Cn, (pz, pr, pc), 1); self.Cn = Cn
        # ---- slabs: runs of vertically adjacent voxels holding >= 2 points
        occ2 = Cn >= 2; start = occ2.copy(); start[1:] &= ~occ2[:-1]; rid = np.cumsum(start, axis=0)
        zz, rr, cc = np.nonzero(occ2)
        if len(zz) == 0:
            return
        lid = (rr.astype(np.int64) * ncx + cc) * (nz + 1) + rid[zz, rr, cc]; uniq, inv = np.unique(lid, return_inverse=True); nl = len(uniq)
        SlabId = np.full((nz, ncz, ncx), -1, np.int32); SlabId[zz, rr, cc] = inv
        l_zt = np.full(nl, -1, np.int64); np.maximum.at(l_zt, inv, zz); l_zb = np.full(nl, nz, np.int64); np.minimum.at(l_zb, inv, zz)
        l_r = np.zeros(nl, np.int64); l_r[inv] = rr; l_c = np.zeros(nl, np.int64); l_c[inv] = cc
        l_cnt = np.bincount(inv, weights=Cn[zz, rr, cc], minlength=nl)
        # per point: its slab and its 10 cm bin above the slab's bottom; the densest 30 cm window is the surface
        sid = SlabId[pz, pr, pc]; has = np.flatnonzero(sid >= 0); sh = sid[has]; yh = y[has]
        l_bot = np.full(nl, np.inf, np.float32); np.minimum.at(l_bot, sh, yh.astype(np.float32))
        NB = 64; bins = np.minimum(((yh - l_bot[sh]) / 0.1).astype(np.int64), NB - 1)
        hist = np.bincount(sh * NB + bins, minlength=nl * NB).reshape(nl, NB); h3 = hist[:, :-2] + hist[:, 1:-1] + hist[:, 2:]; peak = np.argmax(h3, axis=1)
        inb = (bins >= peak[sh]) & (bins <= peak[sh] + 2); sb = sh[inb]
        n_b = np.bincount(sb, minlength=nl).astype(np.float64); l_h = np.where(n_b > 0, np.bincount(sb, weights=yh[inb], minlength=nl) / np.maximum(n_b, 1), l_bot).astype(np.float32)
        l_conc = n_b / np.maximum(l_cnt, 1)
        if dh is not None:
            abv = dh[has][inb] >= a.seen_above; sa = sb[abv]; n_above = np.bincount(sa, minlength=nl).astype(np.float64)
            ya = np.bincount(sa, weights=yh[inb][abv], minlength=nl); use = n_above >= 5; l_h[use] = (ya[use] / n_above[use]).astype(np.float32)
            unseen = ~((n_above >= 5) & (n_above >= a.above_share * n_b))
        else:
            unseen = np.zeros(nl, bool)
        l_zh = np.clip(np.floor(l_h / v).astype(np.int64) - self.vy0, 0, nz - 1)
        # covered: a solid voxel between 0.5 m and the traveller's height above the band
        above = np.zeros(nl, np.int32); z_lo = np.clip(np.floor((l_h + 0.5) / v).astype(np.int64) - self.vy0, 0, nz - 1); z_hi = np.clip(np.floor((l_h + a.agent_h) / v).astype(np.int64) - self.vy0, 0, nz - 1)
        for j in range(int(math.ceil(a.agent_h / v)) + 1):
            zq = np.minimum(z_lo + j, z_hi); above = np.maximum(above, Cn[zq, l_r, l_c])
        # sandwiched: occupied voxels just above the slab's top and just below its bottom
        Sa = np.concatenate([np.zeros((1, ncz, ncx), np.int32), np.cumsum(Cn > 0, axis=0, dtype=np.int32)])
        up2 = Sa[np.minimum(l_zt + 3, nz), l_r, l_c] - Sa[l_zt + 1, l_r, l_c]; dn2 = Sa[l_zb, l_r, l_c] - Sa[np.maximum(l_zb - 2, 0), l_r, l_c]; del Sa
        good = (l_cnt >= a.ground_solid) & (l_conc >= a.min_conc) & (above < a.solid) & ~((up2 > 0) & (dn2 > 0)) & ~unseen & (l_zh < nz - k)
        self.stats = dict(slabs=nl, walls=int((l_conc < a.min_conc).sum()), covered=int((above >= a.solid).sum()), sandwiched=int(((up2 > 0) & (dn2 > 0)).sum()), unseen=int(unseen.sum()), ground=int(good.sum()))
        wz = l_zh[good]; wr = l_r[good]; wc = l_c[good]; h = l_h[good]
        # ---- fill: empty columns within the radius take the layers of the nearest column that has any
        if a.fill > 0 and len(wz):
            from scipy import ndimage
            hasg = np.zeros((ncz, ncx), bool); hasg[wr, wc] = True
            dist, (iy, ix) = ndimage.distance_transform_edt(~hasg, return_indices=True); tr, tc = np.nonzero((~hasg) & (dist * v <= a.fill))
            colidx = wr.astype(np.int64) * ncx + wc; order = np.argsort(colidx, kind="stable"); cs = colidx[order]
            src_col = iy[tr, tc].astype(np.int64) * ncx + ix[tr, tc]; lo_ = np.searchsorted(cs, src_col); hi_ = np.searchsorted(cs, src_col, side="right"); cnt = hi_ - lo_
            tot = int(cnt.sum()); rep_t = np.repeat(np.arange(len(tr)), cnt); within = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt); src = order[lo_[rep_t] + within]
            wc = np.concatenate([wc, tc[rep_t]]); wr = np.concatenate([wr, tr[rep_t]]); wz = np.concatenate([wz, wz[src]]); h = np.concatenate([h, h[src]])
        # ---- the body: a cell with a solid voxel between 0.6 and 1.6 m above it in any column within --body is beside a
        # wall, a fence, a post, and the traveller's centre cannot be there.  The band starts above what a stair rises
        # across that radius (0.22 m a cell), so treads keep their neighbours; the walked ground is added afterwards
        # and is exempt (the camera was there)
        if a.body > 0 and len(wz):
            rc = int(math.ceil(a.body / v)); keep = np.ones(len(wz), bool); nzz = Cn.shape[0]
            zb = np.clip(np.floor((h + 0.6) / v).astype(np.int64) - self.vy0, 0, nzz - 1); zt = np.clip(np.floor((h + 1.6) / v).astype(np.int64) - self.vy0, 0, nzz - 1)
            for dy in range(-rc, rc + 1):
                for dx in range(-rc, rc + 1):
                    if (dx * v) ** 2 + (dy * v) ** 2 > a.body ** 2 + 1e-6:
                        continue
                    r2 = np.clip(wr + dy, 0, ncz - 1); c2 = np.clip(wc + dx, 0, ncx - 1)
                    for j in range(int(math.ceil(1.0 / v)) + 1):
                        zq = np.minimum(zb + j, zt); keep &= Cn[zq, r2, c2] < a.solid
            self.stats["beside_wall"] = int((~keep).sum()); wz, wr, wc, h = wz[keep], wr[keep], wc[keep], h[keep]
        nodes = dict(col=wc, row=wr, z=wz, h=h.astype(np.float32)); nodes["n"] = len(wc)
        # ---- walked ground: each camera's floor joins its column's nearest layer or becomes a node; consecutive ones link
        self.walk_links = None
        if walked is not None and len(walked):
            we = walked[:, 0]; wn = walked[:, 2]; wh = walked[:, 1] - a.agent_h
            wcol = np.floor(we / v).astype(np.int64) - self.cx0; wrow = np.floor(wn / v).astype(np.int64) - self.cz0; wzz = np.floor(wh / v).astype(np.int64) - self.vy0
            okw = (wcol >= 0) & (wcol < ncx) & (wrow >= 0) & (wrow < ncz) & (wzz >= 0) & (wzz < nz)
            keys = (nodes["row"].astype(np.int64) * ncx + nodes["col"]) * 4096 + nodes["z"]; korder = np.argsort(keys); ksorted = keys[korder]
            mapped = np.full(len(we), -1, np.int64); new = {}; ncol, nrow, nzl, nh = [], [], [], []
            for i in np.flatnonzero(okw):
                base = (int(wrow[i]) * ncx + int(wcol[i])) * 4096; cand = korder[np.searchsorted(ksorted, base):np.searchsorted(ksorted, base + 4096)]
                if len(cand):
                    j = cand[np.argmin(np.abs(nodes["h"][cand] - wh[i]))]
                    if abs(nodes["h"][j] - wh[i]) <= 0.35:
                        mapped[i] = j; continue
                kk = (int(wrow[i]), int(wcol[i]), int(wzz[i]))
                if kk not in new:
                    new[kk] = nodes["n"] + len(ncol); ncol.append(wcol[i]); nrow.append(wrow[i]); nzl.append(wzz[i]); nh.append(wh[i])
                mapped[i] = new[kk]
            if ncol:
                nodes = dict(col=np.concatenate([nodes["col"], ncol]), row=np.concatenate([nodes["row"], nrow]), z=np.concatenate([nodes["z"], nzl]), h=np.concatenate([nodes["h"], np.array(nh, np.float32)]))
                nodes["n"] = len(nodes["col"])
            ok2 = (mapped[:-1] >= 0) & (mapped[1:] >= 0) & (mapped[:-1] != mapped[1:]); self.walk_links = (mapped[:-1][ok2], mapped[1:][ok2])
        nodes["key"] = (nodes["row"].astype(np.int64) * ncx + nodes["col"]) * 4096 + nodes["z"]; self.nodes = nodes
        if graph:
            self._build_graph(); self._frontier()

    def nodes_world(self):
        """The ground cells as absolute voxel indices (east col, north row, height voxel) and heights: for a tiled world."""
        n = self.nodes
        if n is None:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.float32)
        return np.stack([n["col"] + self.cx0, n["row"] + self.cz0, n["z"] + self.vy0], 1).astype(np.int64), n["h"].astype(np.float32)

    # ---- geometry helpers
    def xyz(self, idx):
        n = self.nodes; v = self.p.voxel
        return np.stack([(n["col"][idx] + self.cx0 + 0.5) * v, n["h"][idx], (n["row"][idx] + self.cz0 + 0.5) * v], -1)

    def _occupied(self, E, Y, Nn):
        """Solid voxels (>= solid points) at these world points."""
        v = self.p.voxel; c = np.floor(E / v).astype(np.int64) - self.cx0; r = np.floor(Nn / v).astype(np.int64) - self.cz0; z = np.floor(Y / v).astype(np.int64) - self.vy0
        ok = (c >= 0) & (c < self.ncx) & (r >= 0) & (r < self.ncz) & (z >= 0) & (z < self.nz)
        out = np.zeros(len(E), bool); out[ok] = self.Cn[z[ok], r[ok], c[ok]] >= self.p.solid; return out

    def _build_graph(self):
        a = self.p; n = self.nodes; v = a.voxel; col, row, z, h, keys = n["col"], n["row"], n["z"], n["h"], n["key"]; order = np.argsort(keys); ks = keys[order]
        N = n["n"]; src = []; dst = []; wgt = []; D_dn = int(math.ceil(a.max_drop / v)) + 1
        for dy in range(-a.stride, a.stride + 1):
            for dx in range(-a.stride, a.stride + 1):
                if (dy, dx) == (0, 0):
                    continue
                reach = max(abs(dy), abs(dx)); climb_lim = a.max_climb * reach; D_up = int(math.ceil(climb_lim / v)) + 1
                for dz in range(-D_dn, D_up + 1):
                    r2 = row + dy; c2 = col + dx; z2 = z + dz; ok = (r2 >= 0) & (r2 < self.ncz) & (c2 >= 0) & (c2 < self.ncx) & (z2 >= 0) & (z2 < self.nz)
                    k2 = (r2.astype(np.int64) * self.ncx + c2) * 4096 + z2; j = np.minimum(np.searchsorted(ks, k2), len(ks) - 1); hit = ok & (ks[j] == k2); jb = order[j[hit]]; ia = np.flatnonzero(hit)
                    rise = h[jb] - h[ia]; fine = (rise <= climb_lim) & (-rise <= a.max_drop); ia = ia[fine]; jb = jb[fine]
                    if not len(ia):
                        continue
                    pa = self.xyz(ia) + np.array([0, a.agent_h, 0], np.float32); pb = self.xyz(jb) + np.array([0, a.agent_h, 0], np.float32)
                    seg = np.linalg.norm(pb - pa, axis=1); nsamp = int(math.ceil(seg.max() / v)) + 2; free = np.ones(len(ia), bool)
                    for q in range(nsamp):
                        pt = pa + (pb - pa) * (q / (nsamp - 1)); free &= ~self._occupied(pt[:, 0], pt[:, 1], pt[:, 2])
                    src.append(ia[free]); dst.append(jb[free]); wgt.append(seg[free])
        src = np.concatenate(src) if src else np.zeros(0, np.int64); dst = np.concatenate(dst) if dst else np.zeros(0, np.int64); wgt = np.concatenate(wgt) if wgt else np.zeros(0)
        if self.walk_links is not None and len(self.walk_links[0]):
            ia, ib = self.walk_links; w = np.linalg.norm(self.xyz(ia) - self.xyz(ib), axis=1) + 1e-3
            src = np.concatenate([src, ia, ib]); dst = np.concatenate([dst, ib, ia]); wgt = np.concatenate([wgt, w, w])
        self.graph = coo_matrix((wgt, (src, dst)), shape=(N, N)).tocsr(); self.n_edges = len(src)
        ncomp, lab = connected_components(self.graph, directed=True, connection="weak"); self.main = lab == np.argmax(np.bincount(lab)) if N else np.zeros(0, bool)

    def _frontier(self):
        """Ground of the main piece whose neighbouring column is neither ground within a step, nor something in the body band, nor lower ground."""
        from scipy import ndimage
        a = self.p; n = self.nodes; v = a.voxel; col, row, h = n["col"], n["row"], n["h"]; Cn = self.Cn; nz = self.nz; N = n["n"]
        keys = n["key"]; order = np.argsort(keys); ks = keys[order]; z_of = np.clip(np.floor(h / v).astype(np.int64) - self.vy0, 0, nz - 1)
        zb = np.clip(np.floor((h + 0.2) / v).astype(np.int64) - self.vy0, 0, nz - 1); zt = np.clip(np.floor((h + a.agent_h) / v).astype(np.int64) - self.vy0, 0, nz - 1)
        front = np.zeros(N, bool); fdir = np.zeros((N, 2), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                r2 = row + dy; c2 = col + dx; ok = (r2 >= 0) & (r2 < self.ncz) & (c2 >= 0) & (c2 < self.ncx); r2c = np.clip(r2, 0, self.ncz - 1); c2c = np.clip(c2, 0, self.ncx - 1)
                connected = np.zeros(N, bool); lower = np.zeros(N, bool)
                for dz in range(-24, 5):
                    k2 = (r2c.astype(np.int64) * self.ncx + c2c) * 4096 + z_of + dz; j = np.minimum(np.searchsorted(ks, k2), len(ks) - 1); hit = ok & (ks[j] == k2); h2 = h[order[j]]
                    connected |= hit & (np.abs(h2 - h) <= 1.5 * a.max_climb); lower |= hit & (h2 < h - a.max_climb)
                body = np.zeros(N, np.int32)
                for j in range(int(math.ceil(a.agent_h / v)) + 1):
                    body += Cn[np.minimum(zb + j, zt), r2c, c2c]
                unknown = ~ok | (~connected & ~lower & (body < a.ground_solid)); front |= unknown; fdir += unknown[:, None] * np.array([dx, dy], np.float32)
        front &= self.main; self.front = front; self.fdir = fdir
        grid = np.zeros((self.ncz, self.ncx), np.int32); fi = np.flatnonzero(front); grid[row[fi], col[fi]] = 1
        labels, nlab = ndimage.label(grid, structure=np.ones((3, 3), int)); lab_of = labels[row[fi], col[fi]]; runs = []
        for L in range(1, nlab + 1):
            sel = fi[lab_of == L]
            if len(sel) < a.frontier_min:
                continue
            d = fdir[sel].sum(0); bearing = (math.degrees(math.atan2(d[0], d[1])) + 360) % 360; c = self.xyz(sel).mean(0)
            runs.append(dict(n=int(len(sel)), east=float(c[0]), north=float(c[2]), h=float(c[1]), bearing=float(bearing), cells=sel))
        runs.sort(key=lambda r: -r["n"]); self.runs = runs

    # ---- queries
    def nodes_at(self, east, north, h_hint, tol=0.6):
        """Ground layers within tol of a height, in that column first then within two columns, nearest first."""
        n = self.nodes; v = self.p.voxel; c0 = int(math.floor(east / v)) - self.cx0; r0 = int(math.floor(north / v)) - self.cz0
        keys = n["key"]; order = np.argsort(keys); ks = keys[order]; out = []
        for ring in range(3):
            ring_c = []
            for dr in range(-ring, ring + 1):
                for dc in range(-ring, ring + 1):
                    if max(abs(dr), abs(dc)) != ring:
                        continue
                    c = c0 + dc; r = r0 + dr
                    if not (0 <= c < self.ncx and 0 <= r < self.ncz):
                        continue
                    base = (r * self.ncx + c) * 4096; cand = order[np.searchsorted(ks, base):np.searchsorted(ks, base + 4096)]
                    for j in cand:
                        d = abs(float(n["h"][j]) - h_hint)
                        if d <= tol:
                            ring_c.append((d, int(j)))
            ring_c.sort(); out += [j for _, j in ring_c]
        return out

    def ground_under(self, east, north, y_from):
        """The highest ground layer in that column (or within two) at or below a height: where a camera stands."""
        n = self.nodes; cands = self.nodes_at(east, north, y_from - self.p.agent_h, tol=1.0)
        return cands[0] if cands else None

    def plan(self, start, goal, start_h=None, goal_h=None):
        """Shortest path between two map points (east, north[, height]); returns (points (K,3) east/up/north, length) or (None, note)."""
        S = self.nodes_at(start[0], start[1], start_h if start_h is not None else start[2] if len(start) > 2 else 0.0)
        E = self.nodes_at(goal[0], goal[1], goal_h if goal_h is not None else goal[2] if len(goal) > 2 else 0.0)
        if not S or not E:
            return None, "start" if not S else "goal" + " is not on walkable ground"
        for s_ in S[:6]:
            dist, pred = dijkstra(self.graph, directed=True, indices=int(s_), return_predecessors=True); reach = [e_ for e_ in E if np.isfinite(dist[e_])]
            if reach:
                c = int(reach[0]); cells = []
                while c >= 0:
                    cells.append(c); c = pred[c]
                cells = np.array(cells[::-1]); return self.xyz(cells), float(dist[reach[0]])
        return None, f"no path ({int(np.isfinite(dist).sum()):,} cells reachable from the start)"

    def summary(self):
        s = self.stats if self.nodes is not None else {}
        return (f"{self.n_points:,} points -> {s.get('ground', 0):,} ground slabs of {s.get('slabs', 0):,} ({s.get('walls', 0):,} walls, {s.get('covered', 0):,} covered, {s.get('sandwiched', 0):,} sandwiched, {s.get('unseen', 0):,} not seen from above), {s.get('beside_wall', 0):,} cells beside walls; "
                f"{self.nodes['n'] if self.nodes else 0:,} cells, {getattr(self, 'n_edges', 0):,} steps, main piece {100 * float(self.main.mean()) if self.main is not None and len(self.main) else 0:.0f}%, frontier {int(self.front.sum()) if self.front is not None else 0:,} cells in {len(self.runs)} runs")


class GlobalWorld(GroundWorld):
    """One growing world for the whole map, rebuilt by tiles.  Ground is per column, so a tile's cells depend only
    on the points in it (plus a metre of halo for the fill); a keyframe's points reach --d-max from its camera, so a
    new keyframe dirties the tiles within that disc and nothing else is touched.  The count grid is global and dense
    (grown when the map grows), the graph and the frontier are rebuilt over all cells after the dirty tiles."""

    def __init__(self, params: NavParams, tile: float = 16.0, y_range=(-10.0, 30.0)):
        self.p = params; self.tile = tile; v = params.voxel; self.tile_cells = int(round(tile / v))
        self.vy0 = int(math.floor(y_range[0] / v)); self.nz = int(math.ceil(y_range[1] / v)) - self.vy0 + int(math.ceil(params.agent_h / v)) + 2
        self.cx0 = self.cz0 = None; self.ncx = self.ncz = 0; self.Cn = None; self.tiles = {}; self.nodes = None; self.graph = None; self.front = None; self.runs = []; self.main = None
        self.n_points = 0; self.stats = {}; self.walk_links = None; self.t_tiles = 0.0; self.t_graph = 0.0

    def tiles_in_disc(self, east, north, radius):
        """Tile keys (ti, tj) whose square meets the disc."""
        t = self.tile; out = set()
        for ti in range(int(math.floor((east - radius) / t)), int(math.floor((east + radius) / t)) + 1):
            for tj in range(int(math.floor((north - radius) / t)), int(math.floor((north + radius) / t)) + 1):
                cx = min(max(east, ti * t), (ti + 1) * t); cz = min(max(north, tj * t), (tj + 1) * t)
                if (cx - east) ** 2 + (cz - north) ** 2 <= radius * radius:
                    out.add((ti, tj))
        return out

    def _ensure_extent(self, keys):
        """Grow the dense count grid to hold these tiles (the existing counts are kept)."""
        v = self.p.voxel; tc = self.tile_cells
        c0 = min(k[0] for k in keys) * tc; c1 = (max(k[0] for k in keys) + 1) * tc; r0 = min(k[1] for k in keys) * tc; r1 = (max(k[1] for k in keys) + 1) * tc
        if self.Cn is None:
            self.cx0, self.cz0 = c0 - tc, r0 - tc; self.ncx, self.ncz = c1 - c0 + 2 * tc, r1 - r0 + 2 * tc; self.Cn = np.zeros((self.nz, self.ncz, self.ncx), np.int32); return
        ncx0, ncz0 = self.cx0, self.cz0; ncx1, ncz1 = self.cx0 + self.ncx, self.cz0 + self.ncz
        if c0 >= ncx0 and c1 <= ncx1 and r0 >= ncz0 and r1 <= ncz1:
            return
        nx0 = min(ncx0, c0 - tc); nz0 = min(ncz0, r0 - tc); nx1 = max(ncx1, c1 + tc); nz1 = max(ncz1, r1 + tc)
        Cn = np.zeros((self.nz, nz1 - nz0, nx1 - nx0), np.int32); Cn[:, ncz0 - nz0:ncz1 - nz0, ncx0 - nx0:ncx1 - nx0] = self.Cn
        self.Cn = Cn; self.cx0, self.cz0 = nx0, nz0; self.ncx, self.ncz = nx1 - nx0, nz1 - nz0

    def rebuild_tiles(self, keys, points_in_box):
        """Recompute these tiles.  points_in_box(e0, e1, n0, n1) -> (P (N,3), dh (N,)) of the owned points inside that box."""
        import time as _t
        t0 = _t.time(); keys = sorted(keys)
        if not keys:
            return
        self._ensure_extent(keys); a = self.p; v = a.voxel; t = self.tile; tc = self.tile_cells; halo = max(a.fill, 2 * v) + 0.01
        for (ti, tj) in keys:
            e0, e1, n0, n1 = ti * t, (ti + 1) * t, tj * t, (tj + 1) * t
            P, dh = points_in_box(e0 - halo, e1 + halo, n0 - halo, n1 + halo)
            c0 = ti * tc - self.cx0; r0 = tj * tc - self.cz0; self.Cn[:, r0:r0 + tc, c0:c0 + tc] = 0
            if len(P) < a.ground_solid:
                self.tiles.pop((ti, tj), None); continue
            w = GroundWorld(P, dh, a, walked=None, graph=False)
            # the tile's columns of the global count grid, from the tile world's grid
            gc0 = max(w.cx0, ti * tc); gc1 = min(w.cx0 + w.ncx, (ti + 1) * tc); gr0 = max(w.cz0, tj * tc); gr1 = min(w.cz0 + w.ncz, (tj + 1) * tc)
            if gc1 > gc0 and gr1 > gr0:
                z_lo = max(w.vy0, self.vy0); z_hi = min(w.vy0 + w.Cn.shape[0], self.vy0 + self.nz)
                if z_hi > z_lo:
                    self.Cn[z_lo - self.vy0:z_hi - self.vy0, gr0 - self.cz0:gr1 - self.cz0, gc0 - self.cx0:gc1 - self.cx0] = w.Cn[z_lo - w.vy0:z_hi - w.vy0, gr0 - w.cz0:gr1 - w.cz0, gc0 - w.cx0:gc1 - w.cx0]
            vox, h = w.nodes_world()
            inside = (vox[:, 0] >= ti * tc) & (vox[:, 0] < (ti + 1) * tc) & (vox[:, 1] >= tj * tc) & (vox[:, 1] < (tj + 1) * tc) & (vox[:, 2] >= self.vy0) & (vox[:, 2] < self.vy0 + self.nz)
            if inside.any():
                self.tiles[(ti, tj)] = dict(vox=vox[inside], h=h[inside], n_points=len(P), stats=w.stats)
            else:
                self.tiles.pop((ti, tj), None)
        self.t_tiles += _t.time() - t0

    def finalize(self, walked):
        """All tiles' cells into one node set, the walked ground, the graph and the frontier."""
        import time as _t
        t0 = _t.time(); a = self.p; v = a.voxel
        if not self.tiles:
            self.nodes = None; return
        vox = np.concatenate([t_["vox"] for t_ in self.tiles.values()]); h = np.concatenate([t_["h"] for t_ in self.tiles.values()])
        self.n_points = sum(t_["n_points"] for t_ in self.tiles.values()); self.stats = {k: sum(t_["stats"].get(k, 0) for t_ in self.tiles.values()) for k in ("slabs", "walls", "covered", "sandwiched", "unseen", "ground", "beside_wall")}
        col = vox[:, 0] - self.cx0; row = vox[:, 1] - self.cz0; z = vox[:, 2] - self.vy0; ncx, ncz, nz = self.ncx, self.ncz, self.nz
        nodes = dict(col=col, row=row, z=z, h=h.astype(np.float32)); nodes["n"] = len(col)
        self.walk_links = None
        if walked is not None and len(walked):
            we = walked[:, 0]; wn = walked[:, 2]; wh = walked[:, 1] - a.agent_h
            wcol = np.floor(we / v).astype(np.int64) - self.cx0; wrow = np.floor(wn / v).astype(np.int64) - self.cz0; wzz = np.floor(wh / v).astype(np.int64) - self.vy0
            okw = (wcol >= 0) & (wcol < ncx) & (wrow >= 0) & (wrow < ncz) & (wzz >= 0) & (wzz < nz)
            keys = (nodes["row"].astype(np.int64) * ncx + nodes["col"]) * 4096 + nodes["z"]; korder = np.argsort(keys); ksorted = keys[korder]
            mapped = np.full(len(we), -1, np.int64); new = {}; ncol, nrow, nzl, nh = [], [], [], []
            for i in np.flatnonzero(okw):
                base = (int(wrow[i]) * ncx + int(wcol[i])) * 4096; cand = korder[np.searchsorted(ksorted, base):np.searchsorted(ksorted, base + 4096)]
                if len(cand):
                    j = cand[np.argmin(np.abs(nodes["h"][cand] - wh[i]))]
                    if abs(nodes["h"][j] - wh[i]) <= 0.35:
                        mapped[i] = j; continue
                kk = (int(wrow[i]), int(wcol[i]), int(wzz[i]))
                if kk not in new:
                    new[kk] = nodes["n"] + len(ncol); ncol.append(wcol[i]); nrow.append(wrow[i]); nzl.append(wzz[i]); nh.append(wh[i])
                mapped[i] = new[kk]
            if ncol:
                nodes = dict(col=np.concatenate([nodes["col"], ncol]), row=np.concatenate([nodes["row"], nrow]), z=np.concatenate([nodes["z"], nzl]), h=np.concatenate([nodes["h"], np.array(nh, np.float32)]))
                nodes["n"] = len(nodes["col"])
            ok2 = (mapped[:-1] >= 0) & (mapped[1:] >= 0) & (mapped[:-1] != mapped[1:]); self.walk_links = (mapped[:-1][ok2], mapped[1:][ok2])
        nodes["key"] = (nodes["row"].astype(np.int64) * ncx + nodes["col"]) * 4096 + nodes["z"]; self.nodes = nodes
        self._build_graph(); self._frontier(); self.t_graph += _t.time() - t0
