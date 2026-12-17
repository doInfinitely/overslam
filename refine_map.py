#!/usr/bin/env python
"""Multi-view consistency filter for Overslam passive sessions.

Loads per-burst clouds saved by mei_cartographer (--passive) and keeps only
voxels that were seen from at least MIN_BURSTS distinct burst poses.

Fan/streak artifacts come from a single burst projecting depth rays in one
direction — they won't be reinforced by other bursts from different angles.
Real geometry gets hit from multiple viewpoints as the camera moves.

Usage:
    python refine_map.py --map kingsrow [--maps-dir maps]
    python refine_map.py --map kingsrow --voxel 0.10 --min-bursts 2
"""
import argparse
from pathlib import Path

import numpy as np

VOXEL      = 0.10   # consistency-check voxel size (metres)
MIN_BURSTS = 2      # minimum distinct burst views to keep a voxel


def load_bursts(map_dir: Path):
    clouds_flat = np.load(map_dir / "burst_clouds.npy")
    offsets     = np.load(map_dir / "burst_offsets.npy")
    N = len(offsets) - 1
    print(f"loaded {N} bursts  ({len(clouds_flat):,} total pts)")
    return clouds_flat, offsets, N


def consistency_filter(clouds_flat: np.ndarray, offsets: np.ndarray,
                       N: int, voxel: float, min_bursts: int) -> np.ndarray:
    """Keep only points whose voxel was seen from >= min_bursts distinct bursts."""

    # Assign burst index to every point.
    burst_idx = np.empty(len(clouds_flat), dtype=np.int32)
    for b in range(N):
        burst_idx[offsets[b]:offsets[b + 1]] = b

    # Voxel key — pack (i, j, k) into one int64.
    # Shift by SHIFT so negative world coords become positive indices.
    SHIFT = 2000          # handles ±200 m at the chosen voxel size
    SIZE  = SHIFT * 2
    vi = (np.floor(clouds_flat[:, 0] / voxel).astype(np.int64) + SHIFT).clip(0, SIZE - 1)
    vj = (np.floor(clouds_flat[:, 1] / voxel).astype(np.int64) + SHIFT).clip(0, SIZE - 1)
    vk = (np.floor(clouds_flat[:, 2] / voxel).astype(np.int64) + SHIFT).clip(0, SIZE - 1)
    key = vi * SIZE * SIZE + vj * SIZE + vk

    # Sort by (voxel key, burst index) so unique (voxel, burst) pairs are
    # contiguous and easy to count without a Python loop.
    order   = np.lexsort((burst_idx, key))
    key_s   = key[order]
    burst_s = burst_idx[order]

    # Monotonic voxel ID (0, 0, …, 1, 1, …, 2, …)
    voxel_id = np.cumsum(
        np.concatenate([[True], key_s[1:] != key_s[:-1]])) - 1
    n_voxels = int(voxel_id[-1]) + 1

    # Count unique bursts per voxel: a new (voxel, burst) pair starts wherever
    # either key or burst changes.
    new_pair = np.concatenate(
        [[True],
         (key_s[1:] != key_s[:-1]) | (burst_s[1:] != burst_s[:-1])])
    n_unique = np.zeros(n_voxels, dtype=np.int32)
    np.add.at(n_unique, voxel_id[new_pair], 1)

    # Keep points whose voxel has enough distinct burst contributors.
    keep      = n_unique[voxel_id] >= min_bursts
    filtered  = clouds_flat[order[keep]]

    kept_vox  = int((n_unique >= min_bursts).sum())
    print(f"voxels total: {n_voxels:,}   kept (>={min_bursts} bursts): {kept_vox:,}  "
          f"({kept_vox/n_voxels*100:.1f}%)")
    print(f"points total: {len(clouds_flat):,}   kept: {len(filtered):,}  "
          f"({len(filtered)/len(clouds_flat)*100:.1f}%)")
    return filtered


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map",        default="kingsrow")
    ap.add_argument("--maps-dir",   default="maps")
    ap.add_argument("--voxel",      type=float, default=VOXEL,
                    help=f"consistency voxel size in metres (default {VOXEL})")
    ap.add_argument("--min-bursts", type=int,   default=MIN_BURSTS,
                    help=f"minimum distinct burst views to keep (default {MIN_BURSTS})")
    args = ap.parse_args()

    map_dir = Path(args.maps_dir) / args.map
    for fname in ("burst_clouds.npy", "burst_offsets.npy"):
        if not (map_dir / fname).exists():
            print(f"ERROR: {map_dir / fname} not found.")
            print("Capture a passive session with the updated cartographer first.")
            return

    clouds_flat, offsets, N = load_bursts(map_dir)

    print(f"filtering  voxel={args.voxel} m  min_bursts={args.min_bursts}…")
    filtered = consistency_filter(clouds_flat, offsets, N,
                                  voxel=args.voxel,
                                  min_bursts=args.min_bursts)

    out_path = map_dir / "cloud.npy"
    np.save(out_path, filtered)
    print(f"saved → {out_path}")
    print("run render_map.py to visualise.")


if __name__ == "__main__":
    main()
