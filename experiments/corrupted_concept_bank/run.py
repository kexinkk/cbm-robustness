"""Corrupted concept bank runner — corruption-AFTER-step-1 ablation.

Two stages (one sbatch each):

  build_segcrop  GPU. Corrupt each Phase-1 subset image, re-cut crops with the
                 saved clean SAM2 bboxes, CLIP-embed → corrupted segcrop blob.
                 Tar-stage the dataset ($TMPDIR) — see scripts/slurm/.

  bank_eval      KMeans → corrupted centroids; Hungarian drift vs the clean bank
                 (RQ1.1); fit StandardScaler+head on CLEAN train and eval the
                 corrupt vs clean bank over the 50-cell grid (RQ1.4 gap). Reads
                 only cached embeddings — no CLIP forward.

Reuses concept_bank_control's verified loaders (load_train/load_cells/
load_test_subset) and fit_bank_head/eval_bank_over_cells — the corrupt bank is
just one more bank condition.

Usage:
    python run.py --phase build_segcrop --dataset imagenet --model CLIP-ViT-B16
    python run.py --phase bank_eval     --dataset imagenet --model CLIP-ViT-B16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets import paths as P  # noqa: E402
from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts, save_cbm_artifacts  # noqa: E402
from cbm.dcbm.pipeline import (  # noqa: E402
    _resolve_dcbm_repo, _read_upstream_emb, _UPSTREAM_DATASET_NAME,
    _DEFAULT_MODEL_TAG, stratified_sampler,
)
from cbm.dcbm.bank_control import fit_bank_head, eval_bank_over_cells  # noqa: E402
from cbm.dcbm.bank import (  # noqa: E402
    load_sam2_bboxes, build_corrupted_segcrop, centroids_from_segcrop, centroid_drift,
    bank_crop_keys, corrupt_bank_keyed, paired_drift,
)
from recovery.eval_grid import load_test_subset  # noqa: E402

CLIP_NAME = {"CLIP-ViT-B16": "ViT-B/16", "CLIP-RN50": "RN50"}
_UPSTREAM_NAME = _UPSTREAM_DATASET_NAME  # {"cifar10": "cifar10", "imagenet": "ImageNet"}
# 50-cell grid (matches the cached test cells / concept_bank_control).
CORRUPTIONS = (
    "motion_blur", "gaussian_noise", "jpeg_compression", "fog",
    "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
    "patch_masking", "row_column_dropout", "structured_pixel_dropout",
)
SEVERITIES = (1, 2, 3, 4, 5)


def load_config() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


# --------------------------------------------------------------------------- #
# clean train + cached test cells (inlined from concept_bank_control/run.py,
# which is stale: it imports pipeline._UPSTREAM_MODEL_TAG, since renamed).
# --------------------------------------------------------------------------- #
def load_train(dataset: str, *, cls_to_idx: dict[str, int], per_class: int, seed: int):
    repo = _resolve_dcbm_repo(None)
    emb_path = repo / "data" / "Embeddings" / f"images_{_UPSTREAM_NAME[dataset]}_train_{_DEFAULT_MODEL_TAG}.torch"
    ids, emb, names = _read_upstream_emb(emb_path)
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


def segcrop_path(cfg: dict, dataset: str, model: str) -> Path:
    """data/Segments/segcrop_<Dataset>_SAM2corrupt-<corr>sev<S>_<model>.torch."""
    repo = _resolve_dcbm_repo(None)
    seg = f"SAM2corrupt-{cfg['corruption']}sev{cfg['severity']}"
    return repo / "data" / "Segments" / f"segcrop_{_UPSTREAM_NAME[dataset]}_{seg}_{model}.torch"


def clean_segcrop_path(dataset: str, model: str) -> Path:
    """data/Segments/segcrop_<Dataset>_SAM2_<model>.torch (the clean blob)."""
    repo = _resolve_dcbm_repo(None)
    return repo / "data" / "Segments" / f"segcrop_{_UPSTREAM_NAME[dataset]}_SAM2_{model}.torch"


# --------------------------------------------------------------------------- #
# subset image resolution (no Lustre tree walk for ImageNet)
# --------------------------------------------------------------------------- #
def resolve_subset_images(dataset: str) -> list[tuple[str, str, str]]:
    """Return (stem, class_label, abs_path) for each Phase-1 subset image.

    ImageNet: wnid is the basename prefix (n01440764_123.JPEG → n01440764), so we
    build the path directly — no 1.28M-file tree walk. CIFAR: basenames don't
    encode class, so we walk the (small, 45k) train tree once.
    """
    repo = _resolve_dcbm_repo(None)
    name = _UPSTREAM_NAME[dataset]
    subset_file = repo / "data" / "Embeddings" / "subsets" / name / f"{name}_rand_50.txt"
    basenames = [ln.strip() for ln in subset_file.read_text().splitlines() if ln.strip()]

    if dataset == "imagenet":
        root = P.imagenet_dir() / "train"   # honours DCBM_IMAGENET_DIR / DCBM_DATA_DIR ($TMPDIR)
        out = []
        for bn in basenames:
            wnid = bn.split("_")[0]
            out.append((Path(bn).stem, wnid, str(root / wnid / bn)))
        return out

    root = P.cifar10_dir() / "train"
    name2path = {p.name: p for p in root.rglob("*.png")}
    out = []
    for bn in basenames:
        p = name2path.get(bn)
        if p is None:
            raise FileNotFoundError(f"subset image {bn} not under {root}")
        out.append((p.stem, p.parent.name, str(p)))
    return out


# --------------------------------------------------------------------------- #
# stage 1 — build corrupted segcrop blob (GPU)
# --------------------------------------------------------------------------- #
def run_build_segcrop(cfg: dict, dataset: str, model: str, device: str) -> None:
    import clip

    out_file = segcrop_path(cfg, dataset, model)
    progress_file = out_file.with_suffix(".progress.json")
    # Resumable: a blob WITH a progress sidecar is partial → resume. Skip only
    # when the blob exists and the sidecar is gone (full subset done).
    if out_file.exists() and not progress_file.exists():
        print(f"[skip] {out_file} complete")
        return

    bboxes = load_sam2_bboxes(dataset)
    subset_images = resolve_subset_images(dataset)
    print(f"[{dataset}/{model}] {len(subset_images)} subset images, "
          f"{len(bboxes)} have bboxes")

    model_obj, preprocess = clip.load(CLIP_NAME[model], device=device)
    model_obj.eval()

    max_seconds = float(os.environ.get("DCBM_BUILD_MAX_SECONDS", "0")) or None
    t0 = time.time()
    build_corrupted_segcrop(
        dataset=dataset, subset_images=subset_images, bboxes=bboxes,
        corruption=cfg["corruption"], severity=cfg["severity"],
        model=model_obj, preprocess=preprocess, device=device,
        out_file=out_file, batch_size=cfg["batch_size"],
        checkpoint_every=cfg.get("checkpoint_every", 2000), max_seconds=max_seconds,
    )
    print(f"[{dataset}/{model}] build_segcrop done in {time.time()-t0:.1f}s")


# --------------------------------------------------------------------------- #
# stage 2 — centroids + drift + fit + eval grid (cached, CPU/GPU)
# --------------------------------------------------------------------------- #
def run_bank_eval(cfg: dict, dataset: str, model: str, device: str) -> None:
    blob_path = segcrop_path(cfg, dataset, model)
    if not blob_path.exists():
        raise FileNotFoundError(f"corrupted segcrop missing — run build_segcrop first: {blob_path}")
    if blob_path.with_suffix(".progress.json").exists():
        raise RuntimeError(
            f"build incomplete (progress sidecar present) for {blob_path.name} — "
            "add more build segments before bank_eval"
        )

    if model != "CLIP-ViT-B16":
        # concept_bank_control loaders + cached cells are ViT-B16. RN50 needs RN50
        # train/test/cell embeddings, which this release does not include.
        raise NotImplementedError(
            f"bank_eval wired for CLIP-ViT-B16; {model} needs RN50 test cells"
        )

    K_req = cfg["n_clusters"][dataset]
    fit_kw = dict(cfg["fit"][dataset])
    method = fit_kw.pop("method")
    per_class = cfg["train_per_class"][dataset]

    t0 = time.time()
    # clean bank (gap baseline) — frozen Phase-1 checkpoint
    ckpt = cfg["clean_bank_ckpt"][dataset][model]
    clean_artifacts = load_cbm_artifacts(CHECKPOINT_DIR / ckpt, device="cpu")
    clean_C = clean_artifacts["centroids"].float()

    construction = cfg["bank_construction"][dataset]
    if construction == "keyed":
        # Degenerate K≥pool: every centroid is a medoid (a real crop). Corrupt
        # exactly the frozen bank's crops → corrupt_C[i] = corrupted clean_C[i].
        # (Re-clustering these would be the identity — CIFAR is degenerate.)
        clean_blob = torch.load(clean_segcrop_path(dataset, model), weights_only=False)
        bank_keys = bank_crop_keys(clean_blob, clean_C)
        corrupt_C, kept = corrupt_bank_keyed(blob_path, bank_keys)
        clean_bank = clean_C[kept]                 # align clean to producible corrupt crops
        drift = paired_drift(clean_bank, corrupt_C)
        n_dropped = clean_C.shape[0] - len(kept)
    elif construction == "recluster":
        # Non-degenerate (ImageNet): KMeans over corrupted crops → new medoids.
        corrupt_C = centroids_from_segcrop(blob_path, K_req)
        clean_bank = clean_C
        drift = centroid_drift(clean_C, corrupt_C)
        n_dropped = 0
    else:
        raise ValueError(f"bank_construction must be keyed|recluster, got {construction!r}")
    print(f"[{dataset}/{model}] construction={construction} K_clean={clean_bank.shape[0]} "
          f"K_corrupt={corrupt_C.shape[0]} dropped={n_dropped} "
          f"cos_mean={drift['cos_mean']:.4f} cos_p10={drift['cos_p10']:.4f}")

    # canonical class mapping + cached test cells + clean train (concept_bank_control)
    repo = _resolve_dcbm_repo(None)
    test_path = repo / "data" / "Embeddings" / f"images_{_UPSTREAM_NAME[dataset]}_test_{_DEFAULT_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(test_path)
    cls_to_idx = {c: i for i, c in enumerate(sorted(set(test_names)))}
    num_classes = len(cls_to_idx)

    subset = load_test_subset(dataset, clean_artifacts, device="cpu", **cfg["test_subset"][dataset])
    cells = load_cells(dataset, subset)
    train_emb, train_labels = load_train(dataset, cls_to_idx=cls_to_idx, per_class=per_class, seed=cfg["seed"])

    results = []
    corrupt_fit = None
    for tag, bank in [("clean", clean_bank), ("corrupt", corrupt_C)]:
        tj = time.time()
        scaler, head = fit_bank_head(
            train_emb, train_labels, bank, num_classes=num_classes,
            method=method, seed=cfg["seed"], device=device, **fit_kw,
        )
        if tag == "corrupt":
            corrupt_fit = (scaler, head)
        res = eval_bank_over_cells(
            bank=bank, scaler=scaler, head=head,
            clean_emb=subset.clean_clip_emb, labels=subset.labels, cell_embs=cells,
        )
        results.append({"bank": tag, "clean_acc": res["clean_acc"],
                        "mean_corr": res["mean_corr"], "cells": res["cells"]})
        print(f"  {tag:8s} clean={res['clean_acc']:.4f} mean_corr={res['mean_corr']:.4f} "
              f"({time.time()-tj:.1f}s)")

    # Persist the corrupt bank as a loadable CBM checkpoint (corrupt centroids +
    # the head fit on CLEAN train through that bank + matching scaler) so the
    # *_c_propagation_corrupted_bank / post_hoc_adaptation_corrupted_bank
    # experiments load it via load_cbm_artifacts — no KMeans-2048 re-run.
    scaler_c, head_c = corrupt_fit
    ckpt_dir = CHECKPOINT_DIR / f"{dataset}_corrupted_bank_{cfg['corruption']}sev{cfg['severity']}_{model}"
    save_cbm_artifacts(
        SimpleNamespace(model=head_c, scaler=scaler_c,
                        clustered_concepts=corrupt_C, dataset=dataset),
        ckpt_dir,
        manifest={"corruption": cfg["corruption"], "severity": cfg["severity"],
                  "model": model, "construction": construction,
                  "source_segcrop": blob_path.name, "head_train": "clean"},
    )
    print(f"[{dataset}/{model}] corrupt bank checkpoint -> {ckpt_dir}")

    clean_r = next(r for r in results if r["bank"] == "clean")
    corrupt_r = next(r for r in results if r["bank"] == "corrupt")
    summary = {
        "dataset": dataset, "model": model,
        "corruption": cfg["corruption"], "severity": cfg["severity"],
        "construction": construction, "n_dropped": n_dropped,
        "K_clean": int(clean_bank.shape[0]), "K_corrupt": int(corrupt_C.shape[0]),
        "num_classes": num_classes, "method": method,
        "drift": drift,
        "clean_bank":   {"clean_acc": clean_r["clean_acc"], "mean_corr": clean_r["mean_corr"]},
        "corrupt_bank": {"clean_acc": corrupt_r["clean_acc"], "mean_corr": corrupt_r["mean_corr"]},
        # RQ1.4 headline: cost of the frozen clean bank vs a corruption-aware bank
        "gap_clean_acc": clean_r["clean_acc"] - corrupt_r["clean_acc"],
        "gap_mean_corr": clean_r["mean_corr"] - corrupt_r["mean_corr"],
        "corrupt_bank_ckpt": str(ckpt_dir),
        "wall_seconds": round(time.time() - t0, 1),
        "results": results,
    }
    out_dir = HERE / f"{dataset}_{model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(f"[{dataset}/{model}] bank_eval done in {time.time()-t0:.1f}s -> {out_dir}/summary.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["build_segcrop", "bank_eval"])
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--model", default="CLIP-ViT-B16", choices=["CLIP-ViT-B16", "CLIP-RN50"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config()
    device = args.device or cfg["device"]
    if not torch.cuda.is_available():
        device = "cpu"

    if args.phase == "build_segcrop":
        run_build_segcrop(cfg, args.dataset, args.model, device)
    else:
        run_bank_eval(cfg, args.dataset, args.model, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
