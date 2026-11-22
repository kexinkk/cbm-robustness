#!/usr/bin/env python
"""Component 1 — shared corrupted-TRAIN raw-z producer (family-agnostic).

Generates the one artifact the plan under-scoped: raw CLIP embeddings z(x) of the
corrupted fit-split images. z is backbone-only, so it is shared across LF-CBM,
PCBM, and every bank — each family derives its own activations from it downstream.

Reuses pair_gen's vendored corruption path (`apply_corruption_train`): the 4
Hendrycks types applied algorithmically (distributed CIFAR-10-C/ImageNet-C are
test-only) + the 6 sensor types, with DCBM ch07's exact per-image seed
convention `hash((id, corruption, severity))`, so LF/PCBM fit pairs are directly
comparable to DCBM's.

Layout (sibling of data/post_hoc_adaptation/test_clip_emb/):
    <train_z_root>/<ds>/subset.pt              {ids, y}          (fit subset, once)
    <train_z_root>/<ds>/<corr>_sev<s>.pt       {clip_emb, ids}   (30 or 50 cells)

One cell per SLURM array task (skip-if-exists → afterany-safe).

    python embed_corrupt_train_z.py --dataset cifar10 --task-id 0
    python embed_corrupt_train_z.py --dataset imagenet             # all cells

Cell count is per-dataset: cifar10/imagenet cache sev {1,3,5} (30); CUB caches
the full 10x5 grid (50) via `datasets.cub.fit_severities`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions.corruption_eval import (  # noqa: E402
    _clip_forward_factory, _load_clip, resolve_corruptions,
)
from recovery.pair_gen import (  # noqa: E402
    apply_corruption_train, _load_clean_image, iter_train_subset,
)


def _imagenet_subset_from_dir():
    """Fit subset = the images actually present under DCBM_IMAGENET_DIR/train
    (the tar-staged 50/class subset), so every fit image is available locally.
    Labels = sorted(wnid) index — the family loaders' class convention."""
    from datasets.paths import imagenet_dir
    train = imagenet_dir() / "train"
    wnids = sorted(d.name for d in train.iterdir() if d.is_dir())
    cls_to_idx = {w: i for i, w in enumerate(wnids)}
    ids, y, cls = [], [], []
    for w in wnids:
        for p in sorted((train / w).glob("*.JPEG")):
            ids.append(p.name); y.append(cls_to_idx[w]); cls.append(w)
    return ids, torch.tensor(y, dtype=torch.long), cls


def _cub_subset_from_manifest():
    """Fit subset = the full CUB train split (5394 imgs) from the baseline split
    manifest `<basename>\\t<class_name>`. Labels = sorted(class_name) index, the
    convention every CUB family loader uses (cub_corruption_eval._cub_clean_
    propagation, cub_clip_extract). Images resolve under cub_dir()/images/."""
    from datasets.paths import EXPERIMENTS_DIR
    manifest = EXPERIMENTS_DIR / "cub_baseline" / "splits" / "train.txt"
    if not manifest.exists():
        raise FileNotFoundError(f"CUB train manifest missing: {manifest}")
    ids, cls = [], []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        base, class_name = line.split("\t")
        ids.append(base); cls.append(class_name)
    sorted_classes = sorted(set(cls))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    y = torch.tensor([cls_to_idx[c] for c in cls], dtype=torch.long)
    return ids, y, cls


def _subset(cfg: dict, dataset: str):
    """Deterministic fit subset (ids, labels, class_names) — cached to subset.pt.

    cifar10  : full 45k train via iter_train_subset (loose tree, one-off).
    imagenet : the tar-staged 50/class subset dir (DCBM_IMAGENET_DIR/train).
    cub      : the full 5394-img train split from the baseline manifest.
    """
    dcfg = cfg["datasets"][dataset]
    root = REPO_ROOT / cfg["cache"]["train_z_root"] / dataset
    root.mkdir(parents=True, exist_ok=True)
    sp = root / "subset.pt"
    if sp.exists():
        b = torch.load(sp, map_location="cpu")
        if b.get("cls") is not None:
            return b["ids"], b["y"], b["cls"], root
        # legacy subset.pt (no class names): fine — all cells already embedded,
        # cls only needed to re-embed. Return empty cls; callers re-embedding will
        # not reach here because cells skip-if-exists.
        return b["ids"], b["y"], b.get("cls", []), root
    if dataset == "imagenet":
        ids, y, cls = _imagenet_subset_from_dir()
    elif dataset == "cub":
        ids, y, cls = _cub_subset_from_manifest()
    else:
        triples = list(iter_train_subset(
            dataset, int(dcfg["n_per_class"]), split=dcfg["fit_split"], seed=int(cfg["seed"]),
        ))
        ids = [t[0] for t in triples]
        y = torch.tensor([t[1] for t in triples], dtype=torch.long)
        cls = [t[2] for t in triples]
    tmp = sp.with_suffix(f".{os.getpid()}.tmp")   # atomic: array tasks build identical content
    torch.save({"ids": ids, "y": y, "cls": cls}, tmp)
    tmp.replace(sp)
    print(f"[subset] {dataset} fit N={len(ids)} ({dcfg['fit_split']}) → {sp}", flush=True)
    return ids, y, cls, root


def _cells(cfg: dict, dataset: str | None = None):
    """Cells in corr-major order. `fit_severities` is global ({1,3,5} → 30 cells)
    but a dataset may override it: CUB caches the full 10×5=50 grid."""
    corrs = resolve_corruptions(cfg["corruption_set"])
    sevs = cfg["fit_severities"]
    if dataset is not None:
        sevs = cfg["datasets"][dataset].get("fit_severities") or sevs
    return [(c, s) for c in corrs for s in list(sevs)]


def generate_cell(cfg: dict, dataset: str, task_id: int, forward=None) -> None:
    ids, y, cls, root = _subset(cfg, dataset)
    corruption, severity = _cells(cfg, dataset)[task_id]
    out = root / f"{corruption}_sev{severity}.pt"
    if out.exists():
        print(f"[cell] {dataset} {corruption}_sev{severity} exists, skipping")
        return
    if forward is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = _load_clip(device, clip_arch=cfg["clip_name"])
        forward = _clip_forward_factory(model, preprocess, device)

    t0 = time.time()
    embs = []
    bs = 512
    for start in range(0, len(ids), bs):
        chunk_ids = ids[start:start + bs]
        chunk_cls = cls[start:start + bs]
        imgs = []
        for image_id, class_name in zip(chunk_ids, chunk_cls):
            clean = _load_clean_image(dataset, image_id, class_name, cfg["datasets"][dataset]["fit_split"])
            seed = hash((image_id, corruption, severity)) & 0xFFFFFFFF
            imgs.append(apply_corruption_train(dataset, clean, corruption, severity, seed=seed))
        embs.append(forward(np.stack(imgs)).float())
        if start % (bs * 20) == 0:
            print(f"[cell] {corruption}_sev{severity} {start+len(chunk_ids)}/{len(ids)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    clip_emb = torch.cat(embs).cpu().float()
    tmp = out.with_suffix(".tmp")
    torch.save({"clip_emb": clip_emb, "ids": ids}, tmp)
    tmp.rename(out)
    print(f"[cell] wrote {out}  z={tuple(clip_emb.shape)}  ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cifar10", "imagenet", "cub"))
    ap.add_argument("--task-id", type=int,
                    default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    n_cells = len(_cells(cfg, args.dataset))
    if args.task_id >= 0:
        generate_cell(cfg, args.dataset, args.task_id)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = _load_clip(device, clip_arch=cfg["clip_name"])
        forward = _clip_forward_factory(model, preprocess, device)
        for t in range(n_cells):
            generate_cell(cfg, args.dataset, t, forward=forward)


if __name__ == "__main__":
    main()
