"""CLIP zero-shot text head: class names in label-index order and prompt encoding."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Sequence

import torch

# CIFAR-10 standard ordering (alphabetical = sorted(set(class_names))). 10 classes.
CIFAR10_CLASS_NAMES: List[str] = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

DEFAULT_PROMPT_TEMPLATE = "a photo of a {}."


def _imagenet_classes_path() -> Path:
    repo = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
    return repo / "data" / "classes" / "imagenet_classes.txt"


def class_names_for(dataset: str) -> List[str]:
    """Human-readable class names in label-index order.

    Index `i` corresponds to the `i`-th sorted class of the cached embeddings:
      - cifar10: alphabetical {airplane ... truck}
      - imagenet: wnid-sorted (standard ImageNet-1k), matches DCBM's
        `data/classes/imagenet_classes.txt` exactly.
    """
    if dataset == "cifar10":
        return list(CIFAR10_CLASS_NAMES)
    if dataset == "imagenet":
        p = _imagenet_classes_path()
        if not p.exists():
            raise FileNotFoundError(f"imagenet class list missing: {p}")
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]
    raise ValueError(f"unknown dataset: {dataset!r}")


def encode_class_text(
    clip_model,
    class_names: Sequence[str],
    *,
    templates: Iterable[str] = (DEFAULT_PROMPT_TEMPLATE,),
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Encode `class_names` with the CLIP text encoder; return a (C, D) unit-norm matrix.

    Templates are averaged in feature space (cosine-normalized first, then averaged,
    then re-normalized), the standard CLIP zero-shot recipe.
    """
    import clip
    feats_per_template = []
    for tpl in templates:
        prompts = [tpl.format(name) for name in class_names]
        tokens = clip.tokenize(prompts).to(device)
        with torch.no_grad():
            feats = clip_model.encode_text(tokens).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        feats_per_template.append(feats)
    stacked = torch.stack(feats_per_template).mean(0)
    return stacked / stacked.norm(dim=-1, keepdim=True)
