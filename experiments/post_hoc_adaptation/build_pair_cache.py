"""Phase 5 — pre-build monolithic per-cell caches for pair-gen activations.

The pair-gen output is per-image `.pt` files in `data/post_hoc_adaptation/<ds>/<split>/<cell>/<image_id>.pt`.
Per-file Lustre overhead (~50 ms/file even with thread pool) makes the
retrain runners run for hours. This script reads each cell once and writes a
stacked `<cell>.cached.pt` sibling — single file read at training time.

CPU-only, runs on cpu_il (~64 cores) for max thread throughput.

Output (sibling to each per-image dir):
    data/post_hoc_adaptation/<ds>/<split>/<cell>.cached.pt
        → {"X": (N, K) tensor, "y": (N,) tensor or None, "image_ids": list[str]}

Skip-if-exists: existing .cached.pt files are not regenerated. Pass
--force to overwrite.

Usage:
    python build_pair_cache.py --dataset cifar10 --split train
    python build_pair_cache.py --dataset imagenet --split train --workers 64
    python build_pair_cache.py --dataset imagenet --split val
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument(
        "--cells", default=None,
        help="Comma-separated cell names to build (default: all subdirs). "
             "Examples: 'clean' or 'clean,motion_blur_sev3'",
    )
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing .cached.pt files.")
    parser.add_argument(
        "--config", default=str(HERE / "config.yaml"),
    )
    args = parser.parse_args()

    # Bump loader workers via env (the _load_cell_dir reads DCBM_LOAD_WORKERS).
    os.environ["DCBM_LOAD_WORKERS"] = str(args.workers)
    # Defer import to after the env is set.
    from recovery.retrain.pooled import _load_cell_dir

    cfg = yaml.safe_load(open(args.config))
    cache_root = REPO_ROOT / cfg["cache"]["root"]
    ds_root = cache_root / args.dataset / args.split
    if not ds_root.exists():
        raise FileNotFoundError(f"pair-gen cache dir missing: {ds_root}")

    # Resolve cell list.
    if args.cells:
        cell_names = [c.strip() for c in args.cells.split(",") if c.strip()]
    else:
        cell_names = sorted(
            d.name for d in ds_root.iterdir()
            if d.is_dir() and not d.name.endswith(".cached")
        )
    print(f"[cache] {args.dataset}/{args.split}: {len(cell_names)} cells; workers={args.workers}")

    t0 = time.time()
    n_built = 0
    n_skipped = 0
    for i, name in enumerate(cell_names):
        cell_dir = ds_root / name
        cached_path = ds_root / f"{name}.cached.pt"
        if cached_path.exists() and not args.force:
            print(f"[cache] {i + 1}/{len(cell_names)} {name}: SKIP exists")
            n_skipped += 1
            continue
        t = time.time()
        X, y, ids = _load_cell_dir(cell_dir)
        wall = time.time() - t
        n_built += 1
        print(f"[cache] {i + 1}/{len(cell_names)} {name}: X={tuple(X.shape)} "
              f"y={'set' if y is not None else 'None'} wall={wall:.1f}s")
    total = time.time() - t0
    print(f"[cache] DONE built={n_built} skipped={n_skipped} total_wall={total:.1f}s")


if __name__ == "__main__":
    main()
