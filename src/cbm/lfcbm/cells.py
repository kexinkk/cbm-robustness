"""Corrupted test-split CLIP-embedding cells for the LF-CBM ablation.

ImageNet: reuse the 50 full-test cells already cached by
experiments/imagenet_c_propagation/<fam>_s<sev>/per_image/ (clip_emb key).

CIFAR-10: those cells stored no clip_emb, so a one-off 50-cell GPU array
regenerates them through the *same* harness (setup_for_cells, seed 42 →
identical corruption realizations as cifar10_c_propagation). CIFAR-10-C is
bulk .npy and the 6 sensor corruptions are synthesized in-memory — no loose
raw tree is iterated and nothing is tarred.
"""

from __future__ import annotations

from pathlib import Path

import torch

from datasets.paths import REPO_ROOT

IMAGENET_PROP_ROOT = REPO_ROOT / "experiments" / "imagenet_c_propagation"


def cell_path(cfg: dict, exp_dir: Path, corruption: str, severity: int) -> Path:
    if cfg["dataset"] == "imagenet":
        d = IMAGENET_PROP_ROOT / f"{corruption}_s{severity}" / "per_image"
        return d / f"{corruption}_s{severity}.pt"
    # Optional shared cache: a repo-relative (or absolute) dir both the LF-CBM
    # and PCBM CUB points read from — the corrupted CLIP embedding z(x) is
    # backbone-only and family-agnostic, so it is embedded ONCE and reused (see
    # generate_cub_cell). Absent from cifar configs, so those still fall through
    # to exp_dir/corrupted_test unchanged.
    ctd = cfg.get("corrupted_test_dir")
    if ctd:
        base = Path(ctd)
        if not base.is_absolute():
            base = REPO_ROOT / base
        return base / f"{corruption}_s{severity}.pt"
    return exp_dir / "corrupted_test" / f"{corruption}_s{severity}.pt"


def load_cell(cfg: dict, exp_dir: Path, corruption: str, severity: int) -> dict:
    """→ {"clip_emb": [N,512] f32, "image_ids": list[str]}"""
    blob = torch.load(cell_path(cfg, exp_dir, corruption, severity), map_location="cpu")
    return {"clip_emb": blob["clip_emb"].float(), "image_ids": list(blob["image_ids"])}


def generate_cifar_cell(cfg: dict, exp_dir: Path, task_id: int) -> None:
    """One (corruption, severity) cell: corrupt full CIFAR-10 test, embed."""
    from corruptions.corruption_eval import resolve_corruptions, setup_for_cells

    corruptions = resolve_corruptions(cfg["corruption_set"])
    severities = tuple(cfg["severities"])
    corruption = corruptions[task_id // len(severities)]
    severity = severities[task_id % len(severities)]

    if split == "train":
        tdir = Path(cfg.get("corrupted_train_dir", "data/train_cells/cub"))
        tdir = tdir if tdir.is_absolute() else REPO_ROOT / tdir
        out = tdir / f"{corruption}_sev{severity}.pt"
    else:
        out = cell_path(cfg, exp_dir, corruption, severity)
    if out.exists():
        print(f"[cell] {corruption}_s{severity} ({split}) exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    harness_cfg = {
        "dataset": "cifar10",
        "seed": 42,  # match cifar10_c_propagation corruption realizations
        "corruption_set": cfg["corruption_set"],
        "severities": list(severities),
        "device": "cuda",
    }
    ctx = setup_for_cells(harness_cfg, full_test=True)

    chunks = []
    for start in range(0, len(ctx.eval_ids), 512):
        ids = ctx.eval_ids[start : start + 512]
        imgs = ctx.corrupt_fn(ids, corruption, severity)
        chunks.append(ctx.clip_forward(imgs))
        del imgs
    clip_emb = torch.cat(chunks).cpu().float()

    torch.save(
        {
            "clip_emb": clip_emb,
            "image_ids": list(ctx.eval_ids),
            "labels": ctx.clean_eval["labels"].cpu(),
        },
        out,
    )
    print(f"[cell] wrote {out} n={len(ctx.eval_ids)}")


def generate_cub_cell(cfg: dict, exp_dir: Path, task_id: int, split: str = "test") -> None:
    """One (corruption, severity) cell: corrupt the full CUB-200 test split (or, with
    split="train", the training split, written as a corrupted-train cell for the
    disjoint-pool d_k: <corrupted_train_dir>/<corruption>_sev<severity>.pt = {"ids", "clip_emb"}
    plus subset.pt = {"ids", "y"}; default dir data/train_cells/cub, see families.yaml)
    in-memory at 224 res, CLIP ViT-B/16 encode, cache the raw embedding.

    Family-agnostic: the saved payload is z(x_corrupted), the backbone-only CLIP
    embedding, reused verbatim by BOTH the LF-CBM and PCBM CUB propagation points
    (they diverge only in what happens after z). Write it once to the shared
    cfg["corrupted_test_dir"]; both families' run_cells read the same file.

    Corruption realizations are IDENTICAL to the DCBM cub_c_propagation cells,
    because this reuses the same cub_corruption_eval corruptor factory: same
    _read_upstream_emb id order, same per-image seed hash((id, corruption,
    severity)) (pin PYTHONHASHSEED=0 in the launcher), same 224 Resize(256)+
    CenterCrop(224) preprocessing. Clean CUB pixels are read from cub_dir()
    (set DCBM_CUB_DIR to the staged image tree).
    """
    from corruptions.corruption_eval import (
        _MODEL_TAG_TO_CLIP_ARCH,
        _clip_forward_factory,
        _load_clip,
        resolve_corruptions,
    )
    from corruptions.cub_corruption_eval import (
        _build_cub_corrupt_fn,
        _cub_upstream_emb_path,
    )
    from cbm.dcbm.pipeline import _read_upstream_emb
    from common.seeding import set_all_seeds

    corruptions = resolve_corruptions(cfg["corruption_set"])
    severities = tuple(cfg["severities"])
    corruption = corruptions[task_id // len(severities)]
    severity = severities[task_id % len(severities)]

    if split == "train":
        tdir = Path(cfg.get("corrupted_train_dir", "data/train_cells/cub"))
        tdir = tdir if tdir.is_absolute() else REPO_ROOT / tdir
        out = tdir / f"{corruption}_sev{severity}.pt"
    else:
        out = cell_path(cfg, exp_dir, corruption, severity)
    if out.exists():
        print(f"[cell] {corruption}_s{severity} ({split}) exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for CUB corruption embedding")
    device = "cuda"
    # Forward parity with cub_corruption_eval.setup_cub_cells (seed 42); the
    # per-image corruption masks are seeded independently by the string hash, so
    # this only fixes the torch/numpy global RNG for deterministic re-runs.
    set_all_seeds(int(cfg.get("forward_seed", 42)))

    model_tag = cfg.get("model_name", "CLIP-ViT-B16")
    clip_arch = _MODEL_TAG_TO_CLIP_ARCH.get(model_tag, "ViT-B/16")

    src = _cub_upstream_emb_path(model_tag)
    if split == "train":
        src = src.with_name(src.name.replace("_test_", "_train_"))
    if not src.exists():
        raise FileNotFoundError(f"CUB upstream stage-1 cache missing: {src}")
    image_ids, _clean_emb, class_names = _read_upstream_emb(src)
    class_names_by_id = dict(zip(image_ids, class_names))

    corrupt_fn = _build_cub_corrupt_fn(class_names_by_id)
    clip_model, preprocess = _load_clip(device, clip_arch=clip_arch)
    clip_forward = _clip_forward_factory(clip_model, preprocess, device)

    batch = int(cfg.get("embed_batch_size", 256))
    chunks = []
    for start in range(0, len(image_ids), batch):
        ids = image_ids[start : start + batch]
        imgs = corrupt_fn(ids, corruption, severity)
        chunks.append(clip_forward(imgs))
        del imgs
    clip_emb = torch.cat(chunks).cpu().float()

    if split == "train":
        torch.save({"ids": list(image_ids), "clip_emb": clip_emb}, out)
        sub = out.parent / "subset.pt"
        if not sub.exists():
            classes = sorted(set(class_names))
            y = torch.tensor([classes.index(c) for c in class_names], dtype=torch.long)
            torch.save({"ids": list(image_ids), "y": y}, sub)
    else:
        torch.save({"clip_emb": clip_emb, "image_ids": list(image_ids)}, out)
    print(f"[cell] wrote {out} n={len(image_ids)}")
