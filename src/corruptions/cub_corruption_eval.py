"""CUB-200 corruption-cell setup — sibling of `corruption_eval` for a dataset
whose 10 corruptions are ALL generated in-memory (no distributed CUB-C).

`corruption_eval.setup_for_cells` only knows `cifar10` / `imagenet`, where the 4
Hendrycks-natural families are loaded byte-for-byte from distributed CIFAR-10-C /
ImageNet-C trees on disk. CUB has **no** distributed corruption files, so every
cell — natural (Hendrycks) *and* sensor — is synthesised from the clean CUB image
at forward time. Only the clean-side propagation and the corruptor factory differ
from the ImageNet path; the returned `CellContext` is consumed by
`corruption_eval.run_one_cell` unchanged, so the paired-forward math, stage
metrics, per-image dump, and summary layout are identical to ImageNet.

Deployed CBM: loaded from the saved baseline checkpoint
`data/checkpoints/<baseline_name>/{linear_head,centroids,scaler,manifest}` via
`persistence.load_cbm_artifacts` — the same saved-ckpt mechanism ImageNet uses
(NOT a rebuild-from-config at eval time). Produce that checkpoint first with
`experiments/cub_c_propagation/save_artifacts.py`.

I/O discipline: clean images are read from `cub_dir()` — set
`DCBM_CUB_DIR` to the `$TMPDIR`-staged tar tree so no cell iterates the loose
~12k-JPEG tree. Corrupted images are never written to disk.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from corruptions.corruption_eval import (
    _MODEL_TAG_TO_CLIP_ARCH,
    SEVERITIES,
    CellContext,
    _apply_sensor,
    _clip_forward_factory,
    _load_clip,
    resolve_corruptions,
)
from corruptions import (
    HENDRYCKS_IMAGENET_TRANSFORMS,
    apply_hendrycks_imagenet,
)
from datasets.paths import CHECKPOINT_DIR, cub_dir
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import (
    _read_upstream_emb,
    _resolve_dcbm_repo,
    propagate,
    stratified_sampler,
)
from common.seeding import set_all_seeds


# CUB uses the full `CUB_200_2011` token for on-disk trees but `CUB` for the
# cached embedding filename (fork-native casing).
_UPSTREAM_EMB_NAME = "CUB"
_DEFAULT_MODEL_TAG = "CLIP-ViT-B16"


# -----------------------------------------------------------------------------
# CUB clean-image loader + all-in-memory corruptor factory
# -----------------------------------------------------------------------------
def _cub_clean_image(image_id: str, class_name: str) -> np.ndarray:
    """Return a 224×224 CenterCrop'd uint8 RGB clean CUB image.

    Preprocessing matches ImageNet's clean loader (`Resize(256)` +
    `CenterCrop(224)`) so the Hendrycks-natural corruptions stay in their
    224-calibrated regime and the severity corridor mirrors the ImageNet
    column. Path: `cub_dir()/images/<class_name>/<image_id>`.
    """
    p = cub_dir() / "images" / class_name / image_id
    cc = T.Compose([T.Resize(256), T.CenterCrop(224)])
    with Image.open(p) as im:
        return np.asarray(cc(im.convert("RGB")))


def _build_cub_corrupt_fn(class_names_by_id: dict[str, str]):
    """One callable that synthesises every corruption family from the clean
    CUB image — Hendrycks-natural via `apply_hendrycks_imagenet`, sensor via
    `_apply_sensor`. Per-image seed = `hash((image_id, corruption, severity))`,
    matching `corruption_eval`'s sensor seeding (pin `PYTHONHASHSEED` in the
    launcher for cross-resubmit reproducibility).
    """

    def corrupt(image_ids: list[str], corruption: str, severity: int) -> np.ndarray:
        out = []
        for image_id in image_ids:
            clean = _cub_clean_image(image_id, class_names_by_id[image_id])
            seed = hash((image_id, corruption, severity)) & 0xFFFFFFFF
            if corruption in HENDRYCKS_IMAGENET_TRANSFORMS:
                out.append(apply_hendrycks_imagenet(clean, corruption, severity, seed=seed))
            else:
                out.append(_apply_sensor(clean, corruption, severity, seed))
        return np.stack(out)

    return corrupt


# -----------------------------------------------------------------------------
# CUB clean propagation — read cached stage-1 embeddings, run stages 2+3
# -----------------------------------------------------------------------------
def _cub_upstream_emb_path(model_tag: str, dcbm_repo=None):
    repo = _resolve_dcbm_repo(dcbm_repo)
    return repo / "data" / "Embeddings" / f"images_{_UPSTREAM_EMB_NAME}_test_{model_tag}.torch"


def _cub_clean_propagation(
    artifacts: dict,
    *,
    model_tag: str,
    device: str,
    batch_size: int = 1024,
) -> tuple[dict, list[str], dict[str, str]]:
    """Materialize clean stage-1 (read-through) + stages 2+3 for the CUB test
    split. CUB test is 5794 images — cheap enough to recompute per array task,
    so no on-disk cache is kept (unlike ImageNet's 50k `clean_propagation/`).

    Returns `(clean, image_ids, class_names_by_id)` where `clean` has
    `clip_emb / concept_acts / logits / preds / labels`.
    """
    src = _cub_upstream_emb_path(model_tag)
    if not src.exists():
        raise FileNotFoundError(f"CUB upstream stage-1 cache missing: {src}")
    image_ids, clip_emb, class_names = _read_upstream_emb(src)

    # Label order mirrors pipeline.propagate_clean: sorted-set of class strings.
    # CUB class names are zero-padded ("001.…".."200.…") so lexicographic order
    # is numeric order and matches the deployed head's training class order.
    sorted_classes = sorted(set(class_names))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    labels = torch.tensor([cls_to_idx[c] for c in class_names], dtype=torch.long)

    concept_chunks, logits_chunks = [], []
    for start in range(0, clip_emb.shape[0], batch_size):
        out = propagate(clip_emb[start : start + batch_size], artifacts, device=device)
        concept_chunks.append(out["concept_acts"])
        logits_chunks.append(out["logits"])
    concept_acts = torch.cat(concept_chunks, dim=0)
    logits = torch.cat(logits_chunks, dim=0)

    clean = {
        "clip_emb": clip_emb,
        "concept_acts": concept_acts,
        "logits": logits,
        "preds": logits.argmax(dim=-1),
        "labels": labels,
    }
    class_names_by_id = dict(zip(image_ids, class_names))
    return clean, image_ids, class_names_by_id


# -----------------------------------------------------------------------------
# Cell-mode setup (CUB analogue of corruption_eval.setup_for_cells)
# -----------------------------------------------------------------------------
def setup_cub_cells(cfg: dict, *, full_test: bool) -> CellContext:
    """Build a `CellContext` for CUB cells consumable by `run_one_cell`.

    `full_test=True`  → entire clean test set (5794) as eval pool.
    `full_test=False` → stratified `n_per_class` subset (the selection and recovery runs n=1000 =
    5/class × 200).
    """
    seed = int(cfg.get("seed", 42))
    set_all_seeds(seed)

    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("GPU required for corruption evaluation")

    dataset = cfg["dataset"]
    if dataset != "cub":
        raise ValueError(f"setup_cub_cells only handles dataset='cub', got {dataset!r}")
    severities = tuple(cfg.get("severities", SEVERITIES))
    corruptions = resolve_corruptions(cfg["corruption_set"])

    model_tag = cfg.get("model_name", _DEFAULT_MODEL_TAG)
    baseline_name = cfg.get("baseline_name", f"{dataset}_baseline")
    clip_arch = _MODEL_TAG_TO_CLIP_ARCH.get(model_tag, "ViT-B/16")

    art_dir = CHECKPOINT_DIR / baseline_name
    artifacts = load_cbm_artifacts(art_dir, device=device)
    manifest = artifacts["manifest"]
    print(f"[setup] {model_tag} artifacts K={manifest['n_clusters']} "
          f"D={manifest['clip_dim']} C={manifest['num_classes']} "
          f"test_acc={manifest.get('test_accuracy', '?')}")

    t0 = time.time()
    clean, image_ids, class_names_by_id = _cub_clean_propagation(
        artifacts, model_tag=model_tag, device=device,
    )
    print(f"[clean] N={len(image_ids)} took {time.time() - t0:.1f}s")

    if full_test:
        eval_ids = list(image_ids)
        clean_eval = clean
        print(f"[eval] full test set, n={len(eval_ids)}")
    else:
        picked_ids, picked_idx = stratified_sampler(
            image_ids, clean["labels"],
            n_per_class=int(cfg["n_per_class"]),
            n_classes=cfg.get("n_classes"),
            seed=seed,
        )
        idx_t = torch.tensor(picked_idx, dtype=torch.long)
        eval_ids = picked_ids
        clean_eval = {
            "clip_emb": clean["clip_emb"][idx_t],
            "concept_acts": clean["concept_acts"][idx_t],
            "logits": clean["logits"][idx_t],
            "preds": clean["preds"][idx_t],
            "labels": clean["labels"][idx_t],
        }
        print(f"[eval] stratified n={len(eval_ids)}, seed={seed}")

    clip_model, preprocess = _load_clip(device, clip_arch=clip_arch)
    clip_forward = _clip_forward_factory(clip_model, preprocess, device)
    corrupt_fn = _build_cub_corrupt_fn(class_names_by_id)

    return CellContext(
        dataset=dataset,
        severities=severities,
        corruptions=corruptions,
        artifacts=artifacts,
        clean_eval=clean_eval,
        eval_ids=eval_ids,
        clip_forward=clip_forward,
        corrupt_fn=corrupt_fn,
        device=device,
        manifest=manifest,
        seed=seed,
    )
