"""CLIP zero-shot text head and CONDA pseudo-labels.

Class names in label-index order, prompt encoding, zero-shot logits, and the pseudo-labels for
source-free CONDA adaptation (port of `pseudo_labeling(...)` from github.com/jihyechoi77/CONDA
cbm_adapt.py L149-169): per sample, argmax of whichever of CLIP zero-shot (Y_zs) and the deployed
head (Y_lp) is more confident. The pseudo-label is what CSA's Mahalanobis loss and LPA's CE loss
consume (post_hoc_adaptation/conda).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F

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


def clip_zero_shot_logits(
    clip_emb: torch.Tensor,        # (N, D) image embeddings (any norm; we re-normalize)
    text_features: torch.Tensor,   # (C, D) unit-norm, from `encode_class_text`
    *,
    temperature: float = 100.0,    # CLIP's logit_scale default ≈ 100 (≈ exp(4.6))
) -> torch.Tensor:
    """Return (N, C) zero-shot logits = temperature * image · text.T (cosine)."""
    img = clip_emb.float()
    img = img / img.norm(dim=-1, keepdim=True)
    return temperature * (img @ text_features.t())



def _routing_confidence(logits: torch.Tensor) -> torch.Tensor:
    """Per-sample max softmax-prob AFTER per-row standardisation of the logits.

    The routing decision "trust ZS or the head on this sample" must compare
    confidences at a comparable temperature. Our ZS logits are `temperature(100)
    × cosine`, so `softmax(zs)` is near-saturated (max ≈ 1) on every sample while
    the head's softmax is far flatter — comparing raw max-prob degenerates to
    "always ZS" (measured frac_from_zs ≈ 0.86-1.0), which silently turns CONDA's
    self-training into pure CLIP-ZS distillation. Standardising each model's
    logits to unit per-row spread before the softmax removes that scale artefact;
    the per-model argmax is unchanged (temperature is monotone), only the routing
    between the two models is corrected.
    """
    z = logits - logits.mean(dim=1, keepdim=True)
    z = z / z.std(dim=1, keepdim=True).clamp_min(1e-6)
    return F.softmax(z, dim=1).max(dim=1).values



def pseudo_label_ensemble(
    zs_logits: torch.Tensor,       # (N, C) zero-shot logits
    lp_logits: torch.Tensor,       # (N, C) linear-probe logits
    *,
    mode: str = "ensemble",        # "ensemble" | "zs" | "head"
    temp_fair: bool = True,
) -> torch.Tensor:
    """Per-sample pseudo-label from ZS, the CBM head, or their confidence ensemble.

    - ``mode="zs"``   — pure CLIP zero-shot (the distillation baseline TTA must beat).
    - ``mode="head"`` — pure CBM self-training (CONDA-faithful: the model's own
      predictions), the arm that actually feeds concept structure into the loss.
    - ``mode="ensemble"`` — CONDA's per-sample arg of whichever model is more
      confident. ``temp_fair=True`` compares temperature-fair confidences
      (`_routing_confidence`); ``temp_fair=False`` reproduces the scale-broken
      raw-softmax comparison (≈ always-ZS) for A/B against the old behaviour.
    """
    if zs_logits.shape != lp_logits.shape:
        raise ValueError(
            f"shape mismatch: zs {zs_logits.shape} vs lp {lp_logits.shape}"
        )
    zs_arg = zs_logits.argmax(dim=1)
    lp_arg = lp_logits.argmax(dim=1)
    if mode == "zs":
        return zs_arg
    if mode == "head":
        return lp_arg
    if mode != "ensemble":
        raise ValueError(f"mode must be ensemble|zs|head, got {mode!r}")
    if temp_fair:
        zs_conf, lp_conf = _routing_confidence(zs_logits), _routing_confidence(lp_logits)
    else:
        zs_conf = F.softmax(zs_logits, dim=1).max(dim=1).values
        lp_conf = F.softmax(lp_logits, dim=1).max(dim=1).values
    return torch.where(zs_conf >= lp_conf, zs_arg, lp_arg)



def pseudo_label_diagnostics(
    zs_logits: torch.Tensor, lp_logits: torch.Tensor,
    true_labels: torch.Tensor | None = None,
    *,
    mode: str = "ensemble",
    temp_fair: bool = True,
) -> dict:
    """Pseudo-label source mix + accuracy diagnostics for the chosen `mode`.

    Reports the temperature-fair routing split (`frac_from_zs/lp`) alongside the
    raw-softmax split (`frac_from_zs_raw`) so the A/B is visible in the summary.
    `true_labels` is for writeup only — not used in the source-free flow.
    """
    zs_arg = zs_logits.argmax(dim=1)
    lp_arg = lp_logits.argmax(dim=1)
    chose_zs_fair = _routing_confidence(zs_logits) >= _routing_confidence(lp_logits)
    chose_zs_raw = (F.softmax(zs_logits, 1).max(1).values
                    >= F.softmax(lp_logits, 1).max(1).values)
    pseudo = pseudo_label_ensemble(zs_logits, lp_logits, mode=mode, temp_fair=temp_fair)
    out = {
        "mode": mode,
        "frac_from_zs": float(chose_zs_fair.float().mean()),
        "frac_from_lp": float((~chose_zs_fair).float().mean()),
        "frac_from_zs_raw": float(chose_zs_raw.float().mean()),
        "agree_zs_lp": float((zs_arg == lp_arg).float().mean()),
    }
    if true_labels is not None:
        out["acc_pseudo"] = float((pseudo == true_labels).float().mean())
        out["acc_zs"] = float((zs_arg == true_labels).float().mean())
        out["acc_lp"] = float((lp_arg == true_labels).float().mean())
    return out

