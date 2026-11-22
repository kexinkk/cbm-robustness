"""Phase 5 pair generation — activations cache for S3 head retrain + val.

Cache layout (per-image .pt, split-aware):

    <cache_root>/<ds>/<split>/clean/<image_id>.pt
        → {"a": Tensor[K], "y": int}
    <cache_root>/<ds>/<split>/<corruption>_sev<s>/<image_id>.pt
        → {"a": Tensor[K]}

`<split>` is `train` (head fit) or `val` (hyperparameter selection / early
stopping, mirrors Phase-1 baseline's argmax-val sweep protocol). Phase-1
upstream pre-carves both datasets 90/10 train:val:
  cifar10: 45 000 / 5 000 / 10 000 (train/val/test)
  imagenet: 1 153 049 / 128 118 / 50 000

Phase 5 train and val both subset upstream (see config.yaml). Test eval grid
reuses the Phase-2 stratified-test subset under `experiments/textspan_stability/`.

Triples `(a_clean, a_corrupt, y)` reconstructed on-the-fly at S3 training time
by joining on `image_id` across cells (no duplication of `a_clean` per cell).

Skip-if-exists restartable.

Clean activations are derived from the upstream CLIP cache for that split
(`third_party/DCBM/data/Embeddings/images_<Dataset>_<split>_<model>.torch`) — no fresh
CLIP forward needed for clean. Corrupted activations require a fresh CLIP
forward on the corrupted training/val image.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image

from corruptions import (
    CIFAR10C_SELECTED,
    SENSOR_TRANSFORMS,
    apply_hendrycks_cifar10,
    apply_hendrycks_imagenet,
)
from datasets.paths import cifar10_dir, cub_dir, imagenet_dir
from cbm.dcbm.pipeline import propagate, stratified_sampler

# Upstream DCBM file-name casing (cifar10 lowercase, ImageNet PascalCase).
_UPSTREAM_DATASET_NAME = {"cifar10": "cifar10", "imagenet": "ImageNet", "cub": "CUB"}
_UPSTREAM_MODEL_TAG = "CLIP-ViT-B16"

_VALID_SPLITS = ("train", "val")


def _check_split(split: str) -> None:
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")


# =============================================================================
# Upstream embedding loader (split-aware)
# =============================================================================
def _resolve_dcbm_repo(dcbm_repo: Path | None = None) -> Path:
    if dcbm_repo is not None:
        return Path(dcbm_repo)
    return Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))


def _upstream_emb_path(
    dataset: str, split: str, *, dcbm_repo: Path | None = None
) -> Path:
    _check_split(split)
    repo = _resolve_dcbm_repo(dcbm_repo)
    name = _UPSTREAM_DATASET_NAME[dataset]
    return repo / "data" / "Embeddings" / f"images_{name}_{split}_{_UPSTREAM_MODEL_TAG}.torch"


def _read_upstream_emb(
    dataset: str, split: str, *, dcbm_repo: Path | None = None
) -> tuple[list[str], torch.Tensor, list[str]]:
    """Schema: `{filename: [emb_tensor, class_name_str]}`. Order = dict iteration."""
    src = _upstream_emb_path(dataset, split, dcbm_repo=dcbm_repo)
    if not src.exists():
        raise FileNotFoundError(f"upstream {split} embeddings missing: {src}")
    blob = torch.load(str(src), map_location="cpu", weights_only=False)
    image_ids = list(blob.keys())
    embs = torch.stack([blob[k][0].float() for k in image_ids])
    class_names = [blob[k][1] for k in image_ids]
    return image_ids, embs, class_names


# =============================================================================
# Unified corruption application — Hendrycks vendored (4) + sensor existing (6)
# =============================================================================
def apply_corruption_train(
    dataset: str,
    img_uint8_HW3: np.ndarray,
    corruption: str,
    severity: int,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Apply one of the 10 supported corruptions to a clean training/val image.

    Dispatches:
      - 4 Hendrycks {motion_blur, gaussian_noise, jpeg_compression, fog}
        → vendored `apply_hendrycks_{cifar10,imagenet}`
      - 6 sensor {random_pixel_dropout, salt_and_pepper, sparse_random_occlusion,
                  patch_masking, row_column_dropout, structured_pixel_dropout}
        → existing `SENSOR_TRANSFORMS` (torch-based)

    `seed` is the deterministic RNG seed for this (image_id, corruption, severity)
    triple — callers pass `hash((image_id, corruption, severity)) & 0xFFFFFFFF`.
    """
    if corruption in CIFAR10C_SELECTED:  # = IMAGENET_C_SELECTED (same 4 names)
        if dataset == "cifar10":
            return apply_hendrycks_cifar10(
                img_uint8_HW3, corruption, severity, seed=seed
            )
        if dataset in ("imagenet", "cub"):
            # CUB clean images are Resize(256)+CenterCrop(224)'d to the same
            # 224 regime as ImageNet, so the natural-corruption calibration is
            # shared (cub_corruption_eval._build_cub_corrupt_fn does the same).
            return apply_hendrycks_imagenet(
                img_uint8_HW3, corruption, severity, seed=seed
            )
        raise ValueError(f"unknown dataset: {dataset!r}")
    if corruption in SENSOR_TRANSFORMS:
        cls = SENSOR_TRANSFORMS[corruption]
        t = torch.from_numpy(img_uint8_HW3).permute(2, 0, 1)
        gen = torch.Generator().manual_seed((seed or 42) & 0xFFFFFFFF)
        out = cls(severity=severity, generator=gen)(t)
        return out.permute(1, 2, 0).numpy().astype(np.uint8)
    raise ValueError(
        f"unknown corruption: {corruption!r}. "
        f"Choices: {sorted(set(CIFAR10C_SELECTED) | set(SENSOR_TRANSFORMS))}"
    )


# =============================================================================
# Clean image loaders (per dataset, split-aware)
# =============================================================================
def _load_cifar10_image(image_id: str, class_name: str, split: str) -> np.ndarray:
    _check_split(split)
    p = cifar10_dir() / split / class_name / image_id
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def _load_imagenet_image(image_id: str, wnid: str, split: str) -> np.ndarray:
    """Load + Resize(256) + CenterCrop(224) — matches Phase-2 test-side preprocessing."""
    _check_split(split)
    from torchvision import transforms as T
    cc = T.Compose([T.Resize(256), T.CenterCrop(224)])
    from datasets.paths import imagenet_image_path
    p = imagenet_image_path(split, wnid, image_id)
    with Image.open(p) as im:
        return np.asarray(cc(im.convert("RGB")))


def _load_cub_image(image_id: str, class_name: str, split: str) -> np.ndarray:
    """Load + Resize(256) + CenterCrop(224) — matches cub_corruption_eval's
    clean loader (the test-side RQ1 pipeline) so train-fit pairs are in the same
    224 regime as the corrupted-test cells. CUB has a single `images/` tree, so
    `split` selects the fit manifest upstream but not the on-disk path here."""
    _check_split(split)
    from torchvision import transforms as T
    cc = T.Compose([T.Resize(256), T.CenterCrop(224)])
    p = cub_dir() / "images" / class_name / image_id
    with Image.open(p) as im:
        return np.asarray(cc(im.convert("RGB")))


def _load_clean_image(
    dataset: str, image_id: str, class_name: str, split: str
) -> np.ndarray:
    if dataset == "cifar10":
        return _load_cifar10_image(image_id, class_name, split)
    if dataset == "imagenet":
        return _load_imagenet_image(image_id, class_name, split)
    if dataset == "cub":
        return _load_cub_image(image_id, class_name, split)
    raise ValueError(f"unknown dataset: {dataset!r}")


# =============================================================================
# Stratified subset iterator (split-aware)
# =============================================================================
def iter_train_subset(
    dataset: str,
    n_per_class: int,
    *,
    split: str = "train",
    n_classes: int | None = None,
    seed: int = 42,
    dcbm_repo: Path | None = None,
):
    """Yield `(image_id, label_idx, class_name)` for stratified subset of `split`.

    Labels are 0-indexed by sorted class name (matches torchvision ImageFolder
    convention used by Phase 1 baseline). Stratification reuses
    `pipeline.stratified_sampler` for consistency with Phase 2 / Phase 4.

    Note: name retained for back-compat. `split="val"` selects val instead.
    """
    image_ids, _, class_names = _read_upstream_emb(
        dataset, split, dcbm_repo=dcbm_repo
    )
    sorted_classes = sorted(set(class_names))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    labels = torch.tensor([cls_to_idx[c] for c in class_names], dtype=torch.long)
    picked_ids, picked_idx = stratified_sampler(
        image_ids, labels,
        n_per_class=n_per_class,
        n_classes=n_classes,
        seed=seed,
    )
    for pos in picked_idx:
        yield image_ids[pos], int(labels[pos].item()), class_names[pos]


# =============================================================================
# Cache helpers (split-aware)
# =============================================================================
def _cell_dir(cache_root: Path, dataset: str, split: str, cell: str) -> Path:
    _check_split(split)
    return Path(cache_root) / dataset / split / cell


def _todo_filter(
    out_dir: Path,
    items: list,
    *,
    skip_existing: bool,
) -> list:
    """Filter list of (image_id, …) to those whose `<out_dir>/<image_id>.pt` is missing."""
    if not skip_existing:
        return list(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [t for t in items if not (out_dir / f"{t[0]}.pt").exists()]


def _shard_slice(
    items: list, shard_idx: int, n_shards: int
) -> list:
    """Deterministic contiguous slice for shard `shard_idx` of `n_shards`.

    Used by SLURM array tasks. With `n_shards == 1` returns the input unchanged.
    Items are split with `numpy.array_split`-style remainder distribution so
    the union across shards is exact (no double-cover, no gap).
    """
    if n_shards <= 1:
        return list(items)
    if not (0 <= shard_idx < n_shards):
        raise ValueError(
            f"shard_idx={shard_idx} out of range for n_shards={n_shards}"
        )
    n = len(items)
    base, rem = divmod(n, n_shards)
    start = shard_idx * base + min(shard_idx, rem)
    end = start + base + (1 if shard_idx < rem else 0)
    return list(items[start:end])


# =============================================================================
# Pair generation — clean (one-time per (dataset, split))
# =============================================================================
def pair_gen_clean(
    dataset: str,
    artifacts: dict,
    *,
    cache_root: Path,
    n_per_class: int,
    split: str = "train",
    n_classes: int | None = None,
    batch_size: int = 1024,
    device: str = "cuda",
    seed: int = 42,
    dcbm_repo: Path | None = None,
    skip_existing: bool = True,
    shard_idx: int = 0,
    n_shards: int = 1,
) -> dict:
    """Compute clean concept activations for stratified subset of `split`, cache per-image.

    Reuses the upstream CLIP <split>-embeddings cache (Phase 1 output) — no
    fresh CLIP forward needed for clean. Runs only stages 2+3 of the
    DCBM pipeline (centroid bank + scaler).

    Sharding: with `n_shards>1`, processes only the contiguous slice of the
    stratified subset assigned to `shard_idx`. Cell output dir is shared
    across shards; combined with `skip_existing=True` this is array-safe.

    Output:
      `<cache_root>/<dataset>/<split>/clean/<image_id>.pt` → `{"a": Tensor[K], "y": int}`
    """
    _check_split(split)
    print(f"[pair-gen clean] reading upstream {split} embeddings for {dataset} …")
    image_ids, embs, class_names = _read_upstream_emb(
        dataset, split, dcbm_repo=dcbm_repo
    )
    sorted_classes = sorted(set(class_names))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    labels = torch.tensor([cls_to_idx[c] for c in class_names], dtype=torch.long)
    picked_ids, picked_idx = stratified_sampler(
        image_ids, labels,
        n_per_class=n_per_class,
        n_classes=n_classes,
        seed=seed,
    )
    print(f"[pair-gen clean] split={split} subset N={len(picked_ids)} "
          f"(n_per_class={n_per_class})")

    out_dir = _cell_dir(cache_root, dataset, split, "clean")
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [(image_ids[pos], int(labels[pos].item()), pos) for pos in picked_idx]
    items = _shard_slice(items, shard_idx, n_shards)
    if n_shards > 1:
        print(f"[pair-gen clean] shard {shard_idx}/{n_shards} → {len(items)} items "
              f"of {len(picked_ids)} subset")
    todo = _todo_filter(out_dir, items=items, skip_existing=skip_existing)
    print(f"[pair-gen clean] {len(todo)} todo (skip_existing={skip_existing})")
    if not todo:
        return {
            "n_subset": len(picked_ids), "n_shard": len(items),
            "n_new": 0, "out_dir": str(out_dir), "split": split,
            "shard_idx": shard_idx, "n_shards": n_shards,
        }

    n_new = 0
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        chunk_emb = torch.stack([embs[pos] for _, _, pos in chunk])
        out = propagate(chunk_emb, artifacts, device=device)
        for (image_id, y, _), a in zip(chunk, out["concept_acts"]):
            torch.save({"a": a.cpu(), "y": int(y)}, out_dir / f"{image_id}.pt")
        n_new += len(chunk)
        if (start // batch_size) % 10 == 0:
            print(f"  cached {n_new}/{len(todo)}")

    print(f"[pair-gen clean] done — cached {n_new} new")
    return {
        "n_subset": len(picked_ids), "n_shard": len(items),
        "n_new": n_new, "out_dir": str(out_dir), "split": split,
        "shard_idx": shard_idx, "n_shards": n_shards,
    }


# =============================================================================
# Pair generation — one (corruption, severity) cell, split-aware
# =============================================================================
def pair_gen_cell(
    dataset: str,
    corruption: str,
    severity: int,
    artifacts: dict,
    *,
    clip_forward: Callable[[np.ndarray], torch.Tensor],
    cache_root: Path,
    n_per_class: int,
    split: str = "train",
    n_classes: int | None = None,
    batch_size: int = 128,
    device: str = "cuda",
    seed: int = 42,
    dcbm_repo: Path | None = None,
    skip_existing: bool = True,
    shard_idx: int = 0,
    n_shards: int = 1,
) -> dict:
    """Compute corrupted concept activations for one (corruption, severity) cell
    on the requested split.

    Per-image flow:
      1. load clean image from disk (`<ds>/<split>/<class>/<filename>`)
      2. apply corruption with deterministic per-(id, corruption, severity) seed
      3. CLIP forward on corrupted image
      4. `propagate()` → concept_acts (K-dim, post-softmax)
      5. write `<cache_root>/<dataset>/<split>/<corruption>_sev<severity>/<image_id>.pt`

    `clip_forward` is produced by `corruption_eval._clip_forward_factory`.

    Output:
      `<cache_root>/<dataset>/<split>/<corruption>_sev<severity>/<image_id>.pt`
        → `{"a": Tensor[K]}`
    """
    _check_split(split)
    print(f"[pair-gen cell] reading upstream {split} embeddings for {dataset} …")
    image_ids, _, class_names = _read_upstream_emb(
        dataset, split, dcbm_repo=dcbm_repo
    )
    sorted_classes = sorted(set(class_names))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    labels = torch.tensor([cls_to_idx[c] for c in class_names], dtype=torch.long)
    picked_ids, picked_idx = stratified_sampler(
        image_ids, labels,
        n_per_class=n_per_class,
        n_classes=n_classes,
        seed=seed,
    )
    print(f"[pair-gen cell] dataset={dataset} split={split} {corruption} s{severity} "
          f"subset N={len(picked_ids)}")

    out_dir = _cell_dir(cache_root, dataset, split, f"{corruption}_sev{severity}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cls_by_id = {image_ids[pos]: class_names[pos] for pos in picked_idx}
    items = [(image_id, cls_by_id[image_id]) for image_id in picked_ids]
    items = _shard_slice(items, shard_idx, n_shards)
    if n_shards > 1:
        print(f"[pair-gen cell] shard {shard_idx}/{n_shards} → {len(items)} items "
              f"of {len(picked_ids)} subset")
    todo = _todo_filter(out_dir, items=items, skip_existing=skip_existing)
    print(f"[pair-gen cell] {len(todo)} todo (skip_existing={skip_existing})")
    if not todo:
        return {
            "n_subset": len(picked_ids), "n_shard": len(items),
            "n_new": 0, "out_dir": str(out_dir),
            "corruption": corruption, "severity": severity, "split": split,
            "shard_idx": shard_idx, "n_shards": n_shards,
        }

    n_new = 0
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        chunk_imgs = []
        for image_id, class_name in chunk:
            clean = _load_clean_image(dataset, image_id, class_name, split)
            cseed = hash((image_id, corruption, severity)) & 0xFFFFFFFF
            corrupted = apply_corruption_train(
                dataset, clean, corruption, severity, seed=cseed
            )
            chunk_imgs.append(corrupted)
        chunk_imgs_np = np.stack(chunk_imgs)
        chunk_emb = clip_forward(chunk_imgs_np)
        out = propagate(chunk_emb, artifacts, device=device)
        for (image_id, _), a in zip(chunk, out["concept_acts"]):
            torch.save({"a": a.cpu()}, out_dir / f"{image_id}.pt")
        n_new += len(chunk)
        if (start // batch_size) % 5 == 0:
            print(f"  cached {n_new}/{len(todo)}")

    print(f"[pair-gen cell] done — cached {n_new} new")
    return {
        "n_subset": len(picked_ids), "n_shard": len(items),
        "n_new": n_new, "out_dir": str(out_dir),
        "corruption": corruption, "severity": severity, "split": split,
        "shard_idx": shard_idx, "n_shards": n_shards,
    }
