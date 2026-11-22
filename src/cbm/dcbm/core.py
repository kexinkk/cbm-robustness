"""Shared DCBM machinery for the cross-family runners: embedding IO, deployed
artifacts, deployed forward path.

Mirrors the public API of `lfcbm/core.py` and `pcbm/core.py` so
`run_recovery_xfamily.py` / `run_conda_xfamily.py` can treat DCBM as a third
family with no family-specific branches. Self-contained (does NOT import from
lfcbm/pcbm) so the three points stay decoupled; the generic embedding IO is
copied verbatim from lfcbm/core.py, only the concept layer differs.

THE ONE REAL DIFFERENCE — DCBM softmaxes over concepts. The deployed path
 is

    raw   = (z @ C.t()) / (C**2).sum(1)      # per-concept projection, ‖C_k‖²
    acts  = softmax(raw, dim=1)              # <-- LF-CBM / PCBM have NO softmax
    std   = (acts - scaler.mean_) / scaler.scale_
    logits = std @ W.t() + b

LF-CBM and PCBM feed their projection straight into the scaler, so for them
`raw_acts_from_emb` is simultaneously (a) the scaler's input and (b) the
pre-softmax score `d_k` is defined on. For DCBM those two spaces differ, and
the API invariant the runners rely on is (a): `raw_acts_from_emb` must return
**what the scaler consumes**, because `restandardize()` re-estimates (μ,σ) on
it and CONDA's shim treats it as the bank logits. So here `raw_acts_from_emb`
is POST-softmax, matching paper 7.4 ReStd, which fits
`StandardScaler().fit(concept_acts)` on post-softmax activations
(`experiments/imagenet_test_time_restandardization/run_restandardization.py`).

The pre-softmax score that `d_k` and the concept-shift analyses use is exposed
separately as `presoftmax_acts_from_emb`; it is NOT part of the shared API and
the concept-shift runner (`experiments/*_concept_shift_robust_set/run.py`) computes it
from the centroids directly rather than through this module.

Deployed artifact schema (`data/checkpoints/<exp>/`):
    centroids.pt     [K,512]  K-means concept bank (frozen, clean-derived)
    linear_head.pt   OrderedDict {linear.weight [C,K], linear.bias [C]}
    scaler.pkl       sklearn StandardScaler fitted on clean train concept acts
    manifest.json    {n_clusters, num_classes, test_accuracy, ...}
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import torch

from datasets.paths import REPO_ROOT

DCBM_REPO = Path(os.environ.get("DCBM_REPO", REPO_ROOT.parent / "DCBM"))

_DS_CASING = {"cifar10": "cifar10", "imagenet": "ImageNet", "cub": "CUB",
              "skincon": "skincon", "derm7pt": "derm7pt"}


def emb_path(dataset: str, split: str) -> Path:
    ds = _DS_CASING[dataset]
    return DCBM_REPO / "data" / "Embeddings" / f"images_{ds}_{split}_CLIP-ViT-B16.torch"


def load_emb_split(dataset: str, split: str, cache: bool = True):
    """Load a cached clean-embedding dict in deterministic (sorted-id) order.

    Returns (ids, X float32 [N,512], y int64 [N], classes sorted list). Class
    index = position in sorted(unique label strings). Reuses the same workspace
    stack cache the LF-CBM point built — the embeddings are the identical CLIP
    ViT-B/16 files, so no re-stacking.
    """
    from datasets.paths import DATA_DIR

    stack = DATA_DIR / "lfcbm" / dataset / f"stack_{split}.pt"
    if cache and stack.exists():
        b = torch.load(stack, map_location="cpu")
        return b["ids"], b["X"].float(), b["y"], b["classes"]
    blob = torch.load(emb_path(dataset, split), map_location="cpu")
    ids = sorted(blob.keys())
    X = torch.stack([blob[i][0].float() for i in ids])
    labels = [blob[i][1] for i in ids]
    classes = sorted(set(labels))
    cls_to_idx = {c: k for k, c in enumerate(classes)}
    y = torch.tensor([cls_to_idx[l] for l in labels], dtype=torch.long)
    if cache:
        stack.parent.mkdir(parents=True, exist_ok=True)
        tmp = stack.with_suffix(".tmp")
        torch.save({"ids": ids, "X": X.half(), "y": y, "classes": classes}, tmp)
        tmp.rename(stack)
    return ids, X, y, classes


# --- artifacts ---------------------------------------------------------------

def load_artifacts(model_dir: Path, device: str = "cpu") -> dict:
    """Load the deployed DCBM bank + scaler + head into the shared art schema.

    The sklearn scaler is converted to (proj_mean, proj_std) tensors so the
    runners' generic `(a - proj_mean) / proj_std` path applies unchanged;
    `scale_` is sqrt(var_) with ddof=0, exactly what `scaler.transform` divides
    by, so this reproduces the deployed transform bit-for-bit.
    """
    model_dir = Path(model_dir)
    centroids = torch.load(model_dir / "centroids.pt", map_location=device).float()
    with open(model_dir / "scaler.pkl", "rb") as fh:
        scaler = pickle.load(fh)
    head = torch.load(model_dir / "linear_head.pt", map_location=device)
    w_key = "linear.weight" if "linear.weight" in head else "weight"
    b_key = "linear.bias" if "linear.bias" in head else "bias"

    art = {
        "centroids": centroids,
        "norms_sq": (centroids ** 2).sum(dim=1),                       # [K]
        "n_concepts": int(centroids.shape[0]),
        "proj_mean": torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device),
        "proj_std": torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device),
        "W_g": head[w_key].float().to(device),
        "b_g": head[b_key].float().to(device),
        "scaler": scaler,
    }
    mf = model_dir / "manifest.json"
    if mf.exists():
        art["manifest"] = json.loads(mf.read_text())
    # Concept names are not part of the deployed DCBM bank (crop centroids are
    # unnamed; CLIP-Dissect names them post hoc), so expose stable placeholders
    # for any consumer that expects `concepts` alongside the other families.
    art["concepts"] = [f"concept_{k}" for k in range(art["n_concepts"])]
    return art


# --- deployed forward path ---------------------------------------------------

def presoftmax_acts_from_emb(z: torch.Tensor, art: dict) -> torch.Tensor:
    """z [N,512] → pre-softmax per-concept score z·C_kᵀ/‖C_k‖².

    The space `d_k` is defined on. NOT the scaler input —
    see the module docstring. Kept separate from `raw_acts_from_emb` so the two
    meanings never get silently swapped.
    """
    return (z.float() @ art["centroids"].t()) / art["norms_sq"]


def raw_acts_from_emb(z: torch.Tensor, art: dict) -> torch.Tensor:
    """z [N,512] → concept activations the scaler consumes (POST-softmax).

    Shared-API contract: this is the scaler's input for every family, so
    `restandardize()` and CONDA's shim operate in the right space. For DCBM
    that means the softmax is applied here.
    """
    return torch.softmax(presoftmax_acts_from_emb(z, art), dim=1)


def std_acts_from_emb(z: torch.Tensor, art: dict) -> torch.Tensor:
    """z [N,512] → standardized concept activations (what the head reads)."""
    return (raw_acts_from_emb(z, art) - art["proj_mean"]) / art["proj_std"]


def logits_from_std(a: torch.Tensor, art: dict, keep_idx=None) -> torch.Tensor:
    W, b = art["W_g"], art["b_g"]
    if keep_idx is not None:
        return a[:, keep_idx] @ W[:, keep_idx].t() + b
    return a @ W.t() + b
