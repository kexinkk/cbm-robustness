"""Random-bank control runner (clean-trained variant — zero new CLIP forwards).

For each bank condition × seed: build the bank, fit StandardScaler + LogisticRegression
head on clean *train* embeddings, eval on clean + 50 cached corrupted *test* cells.
All embeddings are read from cache (upstream train .torch + test_clip_emb cells) — no
CLIP forward.

Conditions: real (×1), raw (×1), random_clip (×3 seeds), random_gaussian (×3 seeds).

Usage:
    python run.py --dataset cifar10
    python run.py --dataset imagenet --train_per_class 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from cbm.dcbm.pipeline import (  # noqa: E402
    _read_upstream_emb, _resolve_dcbm_repo, _UPSTREAM_DATASET_NAME,
    _DEFAULT_MODEL_TAG as _UPSTREAM_MODEL_TAG, stratified_sampler,
)
from recovery.eval_grid import load_test_subset  # noqa: E402
from cbm.dcbm.bank_control import (  # noqa: E402
    build_control_bank, fit_bank_head, eval_bank_over_cells,
)

CORRUPTIONS = (
    "motion_blur", "gaussian_noise", "jpeg_compression", "fog",
    "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
    "patch_masking", "row_column_dropout", "structured_pixel_dropout",
)
SEVERITIES = (1, 2, 3, 4, 5)
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}
RANDOM_SEEDS = (0, 1, 2)


def _train_emb_path(dataset: str) -> Path:
    repo = _resolve_dcbm_repo(None)
    name = _UPSTREAM_DATASET_NAME[dataset]
    return repo / "data" / "Embeddings" / f"images_{name}_train_{_UPSTREAM_MODEL_TAG}.torch"


def load_train(dataset: str, *, cls_to_idx: dict[str, int], per_class: int, seed: int):
    ids, emb, names = _read_upstream_emb(_train_emb_path(dataset))
    missing = set(names) - set(cls_to_idx)
    if missing:
        raise ValueError(f"{len(missing)} train classes absent from test mapping, e.g. {list(missing)[:3]}")
    labels = torch.tensor([cls_to_idx[n] for n in names], dtype=torch.long)
    _, pick = stratified_sampler(ids, labels, n_per_class=per_class,
                                 n_classes=len(cls_to_idx), seed=seed)
    pos = torch.as_tensor(pick, dtype=torch.long)
    return emb[pos].float(), labels[pos]


def load_cells(dataset: str, subset) -> dict[tuple[str, int], torch.Tensor]:
    cache = REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb" / dataset
    cells = {}
    for corr in CORRUPTIONS:
        for sev in SEVERITIES:
            p = cache / f"{corr}_sev{sev}.pt"
            if not p.exists():
                raise FileNotFoundError(f"cached cell missing: {p}")
            blob = torch.load(p, map_location="cpu")
            if list(blob["image_ids"]) != list(subset.image_ids):
                raise ValueError(f"cell {corr}_sev{sev} image_ids misaligned with subset")
            cells[(corr, sev)] = blob["clip_emb"].float()
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--train_per_class", type=int, default=None,
                    help="train samples/class (default: cifar 1000, imagenet 100)")
    ap.add_argument("--l2_reg", type=float, default=1.0e-4)
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--method", choices=["logreg", "short_sgd", "auto"], default="auto",
                    help="auto: cifar->logreg, imagenet->short_sgd (matches S3-V1)")
    ap.add_argument("--sgd_epochs", type=int, default=10)
    ap.add_argument("--sgd_lr", type=float, default=1.0e-4)
    ap.add_argument("--out_suffix", default="", help="appended to output dir (e.g. '_strong')")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    ds = args.dataset
    per_class = args.train_per_class or (1000 if ds == "cifar10" else 100)
    method = args.method if args.method != "auto" else ("logreg" if ds == "cifar10" else "short_sgd")

    t0 = time.time()
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline", device="cpu")
    centroids = artifacts["centroids"].float()
    K, D = centroids.shape

    # Canonical class mapping from the test upstream cache (matches propagate_clean).
    repo = _resolve_dcbm_repo(None)
    test_path = repo / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_UPSTREAM_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(test_path)
    cls_to_idx = {c: i for i, c in enumerate(sorted(set(test_names)))}
    num_classes = len(cls_to_idx)

    subset = load_test_subset(ds, artifacts, device="cpu", **TEST_SUBSET[ds])
    cells = load_cells(ds, subset)
    train_emb, train_labels = load_train(ds, cls_to_idx=cls_to_idx, per_class=per_class, seed=42)
    print(f"[{ds}] K={K} D={D} C={num_classes} | train={tuple(train_emb.shape)} "
          f"test_subset={len(subset.image_ids)} cells={len(cells)} | load {time.time()-t0:.1f}s",
          flush=True)

    jobs = [("real", None), ("raw", None)]
    jobs += [("random_clip", s) for s in RANDOM_SEEDS]
    jobs += [("random_gaussian", s) for s in RANDOM_SEEDS]

    out_dir = REPO_ROOT / "experiments" / "concept_bank_control" / f"{ds}{args.out_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for kind, bank_seed in jobs:
        tj = time.time()
        bank = build_control_bank(
            kind, real_centroids=centroids, train_emb=train_emb,
            seed=bank_seed if bank_seed is not None else 0,
        )
        scaler, head = fit_bank_head(
            train_emb, train_labels, bank, num_classes=num_classes,
            method=method, l2_reg=args.l2_reg, max_iter=args.max_iter,
            sgd_epochs=args.sgd_epochs, sgd_lr=args.sgd_lr,
            seed=42, device=args.device,
        )
        res = eval_bank_over_cells(
            bank=bank, scaler=scaler, head=head,
            clean_emb=subset.clean_clip_emb, labels=subset.labels, cell_embs=cells,
        )
        tag = kind if bank_seed is None else f"{kind}_s{bank_seed}"
        rec = {"condition": kind, "bank_seed": bank_seed, "tag": tag,
               "feat_dim": (D if bank is None else K),
               "clean_acc": res["clean_acc"], "mean_corr": res["mean_corr"]}
        results.append(rec)
        json.dump({**rec, "cells": res["cells"]}, open(out_dir / f"{tag}.json", "w"), indent=1)
        print(f"  {tag:22s} clean={res['clean_acc']:.4f} mean_corr={res['mean_corr']:.4f} "
              f"({time.time()-tj:.1f}s)", flush=True)

    summary = {"dataset": ds, "K": K, "D": D, "num_classes": num_classes,
               "train_per_class": per_class, "n_test": len(subset.image_ids),
               "method": method, "l2_reg": args.l2_reg, "max_iter": args.max_iter,
               "wall_seconds": round(time.time() - t0, 1), "results": results}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(f"\n[{ds}] done in {time.time()-t0:.1f}s -> {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
