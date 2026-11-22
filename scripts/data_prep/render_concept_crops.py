"""Render per-dataset concept-crops companion sheet.

For each centroid k in the DCBM bank, draws the nearest segcrop thumbnail
labeled `c<k> <class_name>`. Centroids grouped + sorted by class label so
visually-similar concepts cluster together — distinguishes e.g. cifar10
c95 vs c13 (both labeled "airplane" but representing different sub-parts).

Usage (login-node OK; no GPU):
    python scripts/data_prep/render_concept_crops.py --dataset cifar10
    python scripts/data_prep/render_concept_crops.py --dataset imagenet

Outputs:
    output/concept_crops_<dataset>.png   — companion to notebooks/attribution_stability.ipynb §6
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cbm.dcbm.concept_names import (  # noqa: E402
    load_centroid_representative_crops,
    load_concept_names,
)
from datasets.imagenet_labels import wnid_to_name  # noqa: E402


def _pretty(name: str, dataset: str) -> str:
    return wnid_to_name(name) if dataset == "imagenet" else name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("cifar10", "imagenet"), required=True)
    ap.add_argument("--ncols", type=int, default=0,
                    help="Tiles per row (0 = auto: 16 for cifar, 32 for imagenet)")
    ap.add_argument("--tile_px", type=int, default=80)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    names = load_concept_names(args.dataset)
    crops = load_centroid_representative_crops(args.dataset)
    K = len(names)
    print(f"[crops] dataset={args.dataset} K={K} crops_loaded={len(crops)}")

    # Group centroids by class, sort classes alphabetically (by pretty name).
    by_class: dict[str, list[int]] = defaultdict(list)
    for k, name in enumerate(names):
        by_class[name].append(k)
    sorted_classes = sorted(by_class.keys(), key=lambda c: _pretty(c, args.dataset).lower())
    # Flat ordering: class-grouped, k-sorted within each class.
    ordered_k: list[int] = []
    class_of_pos: list[str] = []
    for c in sorted_classes:
        for k in sorted(by_class[c]):
            ordered_k.append(k)
            class_of_pos.append(c)

    ncols = args.ncols or (16 if args.dataset == "cifar10" else 32)
    nrows = (K + ncols - 1) // ncols
    print(f"[crops] layout {nrows} rows × {ncols} cols → {nrows*ncols} cells (K={K})")

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * args.tile_px / 72, nrows * (args.tile_px + 22) / 72),
    )
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    prev_class = None
    for pos in range(nrows * ncols):
        ax = axes[pos]
        ax.axis("off")
        if pos >= K:
            continue
        k = ordered_k[pos]
        cls = class_of_pos[pos]
        crop_path = crops[k]
        try:
            with Image.open(crop_path) as im:
                ax.imshow(im.convert("RGB"))
        except FileNotFoundError:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=6)
        # Tile title: c<k> + pretty class (truncated)
        pretty_cls = _pretty(cls, args.dataset)
        new_class = (cls != prev_class)
        prev_class = cls
        prefix = "▼ " if new_class else "  "
        title = f"{prefix}c{k} {pretty_cls[:14]}"
        ax.set_title(title, fontsize=5.5, pad=1)

    out = Path(args.out) if args.out else REPO_ROOT / "output" / f"concept_crops_{args.dataset}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(
        f"Concept bank centroids — {args.dataset} (K={K}). "
        f"▼ marks first centroid of each class. Centroids sharing a class "
        f"label represent different sub-concepts (visible in the crops).",
        fontsize=10, y=1.0,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[crops] wrote {out}")


if __name__ == "__main__":
    main()
