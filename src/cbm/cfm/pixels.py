"""Pixel side of the CFM feature pass (PROJECT env only).

Reproduces the exact uint8 inputs the cached OpenAI-CLIP families saw, by calling
the same corruptor factories they were generated with:

- cifar10  corrupted: corruption_eval._build_cifar10_corrupt_fn (CIFAR-10-C .npy + sensor)
- imagenet corrupted: corruption_eval._build_imagenet_corrupt_fn (ImageNet-C JPEGs + sensor)
- cub      corrupted: cub_corruption_eval._build_cub_corrupt_fn (all 10 in memory)
- derm7pt  corrupted: derm7pt.data.generate_cell's inner corruptor (replicated verbatim;
                      it is a closure there)
- clean splits: the clean OpenAI embedding extractors' loaders — clip_embed._load_image
  then CLIP's own Resize(224, bicubic)+CenterCrop(224) (applied here, so the stored uint8
  is exactly what CLIP's preprocess would have tensorised); derm7pt clean =
  derm7pt.data.clean_image (Resize256+CenterCrop224), as in derm7pt_clip_extract.py;
  cifar10 clean = raw 32x32 (upsampled downstream, as CLIP does).

Image roots follow the usual env knobs (DCBM_CUB_DIR, DCBM_IMAGENET_DIR, DCBM_IMGNET_C_DIR,
DCBM_DERM7PT_DIR, DCBM_DATA_DIR for the cifar10 tree) -> always the $TMPDIR-staged copies.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
EMB_DIR = DCBM_REPO / "data" / "Embeddings"
TRAIN_SUBSET_FILE = Path(__file__).resolve().parents[3] / "experiments" / "cfm_features" / "imagenet_train100_ids.txt"


def emb_path(emb_name: str, split: str) -> Path:
    return EMB_DIR / f"images_{emb_name}_{split}_CLIP-ViT-B16.torch"


def read_emb(emb_name: str, split: str) -> dict:
    import torch
    return torch.load(str(emb_path(emb_name, split)), map_location="cpu", weights_only=False)


# ----------------------------------------------------------------------------- listings
def imagenet_train_subset(emb_train: dict, per_class: int, seed: int) -> list[str]:
    """Stratified per-class subset of the cached train ids, dict order preserved."""
    by_cls: dict[str, list[int]] = {}
    keys = list(emb_train.keys())
    for i, k in enumerate(keys):
        by_cls.setdefault(emb_train[k][1], []).append(i)
    rng = np.random.default_rng(seed)
    keep = []
    for c in sorted(by_cls):
        idx = by_cls[c]
        assert len(idx) >= per_class, (c, len(idx))
        keep.extend(rng.choice(idx, size=per_class, replace=False).tolist())
    return [keys[i] for i in sorted(keep)]


def listing(dataset: str, ds_cfg: dict, split: str, emb: dict | None = None) -> tuple[list[str], list[str]]:
    """(ids, class strings) of a clean split, in cached-embedding dict order."""
    if dataset == "imagenet" and split == "train":
        ids = TRAIN_SUBSET_FILE.read_text().split()
        # wnid = filename prefix (n01440764_10026.JPEG)
        return ids, [i.split("_")[0] for i in ids]
    emb = emb if emb is not None else read_emb(ds_cfg["emb_name"], split)
    ids = list(emb.keys())
    return ids, [emb[k][1] for k in ids]


# ----------------------------------------------------------------------------- loaders
def _clip_equiv_224(path) -> np.ndarray:
    """clip_embed._load_image + CLIP Resize(224,bicubic)/CenterCrop(224)/->RGB as uint8."""
    from PIL import Image
    from torchvision import transforms as T
    from common.clip_embed import _load_image
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
    return np.asarray(tf(_load_image(str(path))).convert("RGB"))


def _clean_path(dataset: str, split: str, image_id: str, cls: str) -> Path:
    from datasets import paths
    if dataset == "cifar10":
        return paths.cifar10_dir() / split / cls / image_id
    if dataset == "cub":
        return paths.cub_dir() / "images" / cls / image_id
    if dataset == "imagenet":
        # test = ILSVRC val tree; train/val were carved from train_full (staged tar layout)
        sub = "test" if split == "test" else "train_full"
        return paths.imagenet_dir() / sub / cls / image_id
    raise ValueError(dataset)


_DERM_ROWS: dict | None = None


def _derm_path(image_id: str) -> Path:
    global _DERM_ROWS
    from datasets.derm7pt.data import image_path, read_manifest
    if _DERM_ROWS is None:
        _DERM_ROWS = {r["image_id"]: r for s in ("train", "val", "test") for r in read_manifest(s)}
    return image_path(_DERM_ROWS[image_id], "derm")


def _skincon_path(image_id: str) -> Path:
    from datasets.skincon.data import image_path
    return image_path({"image_id": image_id})


def load_clean(dataset: str, split: str, ids: list[str], classes: list[str]) -> np.ndarray:
    out = []
    for i, c in zip(ids, classes):
        if dataset == "derm7pt":
            from datasets.derm7pt.data import clean_image
            out.append(clean_image(_derm_path(i)))
        elif dataset == "skincon":
            from datasets.derm7pt.data import clean_image
            out.append(clean_image(_skincon_path(i)))
        elif dataset == "cifar10":
            from common.clip_embed import _load_image
            out.append(np.asarray(_load_image(str(_clean_path(dataset, split, i, c))).convert("RGB")))
        else:
            out.append(_clip_equiv_224(_clean_path(dataset, split, i, c)))
    return np.stack(out)



def load_corrupted(dataset: str, corruption: str, severity: int, ids: list[str], classes: list[str]) -> np.ndarray:
    by_id = dict(zip(ids, classes))
    if dataset == "cifar10":
        from corruptions.corruption_eval import _build_cifar10_corrupt_fn
        return _build_cifar10_corrupt_fn(by_id)(ids, corruption, severity)
    if dataset == "imagenet":
        from corruptions.corruption_eval import _build_imagenet_corrupt_fn
        return _build_imagenet_corrupt_fn(by_id)(ids, corruption, severity)
    if dataset == "cub":
        from corruptions.cub_corruption_eval import _build_cub_corrupt_fn
        return _build_cub_corrupt_fn(by_id)(ids, corruption, severity)
    if dataset in ("derm7pt", "skincon"):
        # verbatim copy of derm7pt.data.generate_cell(_from_paths)'s inner corrupt()
        from corruptions.corruption_eval import _apply_sensor
        from corruptions.hendrycks_imagenet import (
            HENDRYCKS_IMAGENET_TRANSFORMS, apply_hendrycks_imagenet,
        )
        from datasets.derm7pt.data import clean_image
        imgs = []
        path_of = _derm_path if dataset == "derm7pt" else _skincon_path
        for i in ids:
            clean = clean_image(path_of(i))
            seed = hash((i, corruption, severity)) & 0xFFFFFFFF
            if corruption in HENDRYCKS_IMAGENET_TRANSFORMS:
                imgs.append(apply_hendrycks_imagenet(clean, corruption, severity, seed=seed))
            else:
                imgs.append(_apply_sensor(clean, corruption, severity, seed))
        return np.stack(imgs)
    raise ValueError(dataset)


# ----------------------------------------------------------------------------- train fit pools
XFAM_TRAIN_Z = Path(__file__).resolve().parents[3] / "data" / "post_hoc_adaptation_xfamily" / "train_clip_emb"


def train_fit_listing(dataset: str, ds_cfg: dict) -> tuple[list[str], list[str]]:
    """Fit ids (subset.pt order) + class strings (subset.pt cls, else the cached train emb)."""
    import torch
    b = torch.load(XFAM_TRAIN_Z / dataset / "subset.pt", map_location="cpu", weights_only=False)
    ids, cls = list(b["ids"]), b.get("cls")
    if not cls:
        emb = read_emb(ds_cfg["emb_name"], "train")
        cls = [emb[i][1] for i in ids]
    return ids, list(cls)


def load_train_corrupted(dataset: str, corruption: str, severity: int, ids, classes) -> np.ndarray:
    """= embed_corrupt_train_z.generate_cell: pair_gen._load_clean_image(split='train') +
    apply_corruption_train(seed=hash((id, corruption, severity)))."""
    if dataset in ("derm7pt", "skincon"):
        # skin sets (added 2026-10-07): the test-cell corruptor applied to train images,
        # seed = hash((id, corruption, severity)) as for every other pool
        return load_corrupted(dataset, corruption, severity, ids, classes)
    from recovery.pair_gen import _load_clean_image, apply_corruption_train
    return np.stack([apply_corruption_train(dataset, _load_clean_image(dataset, i, c, "train"),
                                            corruption, severity, seed=hash((i, corruption, severity)) & 0xFFFFFFFF)
                     for i, c in zip(ids, classes)])


def load_train_clean(dataset: str, ids, classes) -> np.ndarray:
    """Clean fit-subset pixels, CLIP-equivalent (as the cached clean train z); ImageNet
    subset images live under imagenet_dir()/train (imagenet_subset.tar layout)."""
    from datasets import paths
    assert dataset == "imagenet", dataset
    return np.stack([_clip_equiv_224(paths.imagenet_image_path("train", c, i)) for i, c in zip(ids, classes)])


def work(args) -> np.ndarray:
    """Pool worker: (dataset, kind, a, b, ids, classes) -> uint8 NHWC."""
    import torch
    torch.set_num_threads(1)
    dataset, kind, a, b, ids, classes = args
    if kind == "clean":
        return load_clean(dataset, a, ids, classes)
    if kind == "train_cell":
        return load_train_corrupted(dataset, a, b, ids, classes)
    if kind == "train_clean":
        return load_train_clean(dataset, ids, classes)
    return load_corrupted(dataset, a, b, ids, classes)
