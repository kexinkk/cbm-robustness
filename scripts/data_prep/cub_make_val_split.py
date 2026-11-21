"""Carve a train/val split from CUB's official train (official CUB has no val).

Mirrors the ImageNet 90/10 per-class carve (`imagenet_split_val.py`, seed 0,
ratio 0.10) but operates on the manifest lists, not a physical symlink tree
(CUB is small and we keep no loose tree — I/O discipline).

DCBM's CUB loader expects images_CUB_{train,val,test}_*.torch, so we need a val
split before stage-2 embedding.

Inputs:
    experiments/cub_baseline/splits/train.txt   official train (5994), "<base>\t<class>"
    experiments/cub_baseline/splits/test.txt     official test (5794)  [untouched]

Outputs (idempotent; reads train_full.txt as source-of-truth once created):
    experiments/cub_baseline/splits/train_full.txt   original official train (preserved)
    experiments/cub_baseline/splits/train.txt        90% per class
    experiments/cub_baseline/splits/val.txt          10% per class
    $DCBM_REPO/data/Embeddings/subsets/CUB/CUB_rand_30.txt   rebuilt from post-carve train

Usage:
    python scripts/data_prep/cub_make_val_split.py
    python scripts/data_prep/cub_make_val_split.py --ratio 0.10 --seed 0 --overwrite
"""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path

from datasets.paths import EXPERIMENTS_DIR

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
SPLIT_DIR = EXPERIMENTS_DIR / "cub_baseline" / "splits"
SUBSET_FILE = DCBM_REPO / "data" / "Embeddings" / "subsets" / "CUB" / "CUB_rand_30.txt"


def _read(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        base, cls = line.split("\t")
        rows.append((base, cls))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=30, help="DCBM subset cap/class")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    train_full = SPLIT_DIR / "train_full.txt"
    train_out = SPLIT_DIR / "train.txt"
    val_out = SPLIT_DIR / "val.txt"

    if val_out.exists() and not args.overwrite:
        print(f"[skip] {val_out} exists (pass --overwrite)")
        return 0

    # Source of truth = train_full.txt; create it from the official train.txt once.
    if not train_full.exists():
        rows = _read(train_out)
        train_full.write_text("\n".join(f"{b}\t{c}" for b, c in rows) + "\n")
        print(f"[write] {train_full} ({len(rows)}) — preserved official train")
    rows = _read(train_full)

    by_cls: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for b, c in rows:
        by_cls[c].append((b, c))

    rng = random.Random(args.seed)
    train_rows, val_rows = [], []
    for cls in sorted(by_cls):
        items = sorted(by_cls[cls])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * args.ratio))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    train_rows.sort()
    val_rows.sort()
    train_out.write_text("\n".join(f"{b}\t{c}" for b, c in train_rows) + "\n")
    val_out.write_text("\n".join(f"{b}\t{c}" for b, c in val_rows) + "\n")

    # Rebuild the DCBM concept subset from post-carve train (no val leakage).
    rng = random.Random(42)
    sub_by_cls: dict[str, list[str]] = defaultdict(list)
    for b, c in train_rows:
        sub_by_cls[c].append(b)
    subset: list[str] = []
    for cls in sorted(sub_by_cls):
        imgs = sorted(sub_by_cls[cls])
        subset.extend(rng.sample(imgs, min(args.cap, len(imgs))))
    SUBSET_FILE.write_text("\n".join(subset) + "\n")

    print(f"train_full={len(rows)}  train={len(train_rows)}  val={len(val_rows)}  "
          f"(ratio={args.ratio}, seed={args.seed})")
    print(f"[write] {train_out}\n[write] {val_out}")
    print(f"[write] {SUBSET_FILE} ({len(subset)}) — rebuilt from post-carve train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
