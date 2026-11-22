"""CLIP-ViT-B/16 wrapper with adaptable LN + differentiable DCBM forward.

SAR adapts only the visual encoder's LayerNorm γ/β. Everything else (CLIP
attention/MLP weights, DCBM bank/scaler/head) is frozen. This module exposes
the LN parameter list and an end-to-end differentiable forward from raw
preprocessed image tensors to DCBM task logits.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def collect_ln_params(visual_encoder: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return (name, param) for every LN weight/bias in CLIP's visual transformer.

    CLIP ViT-B/16 has 26 LN modules × 2 (weight + bias) = 52 tensors, each
    shape [768], totaling ~40k params. See `ln_pre`, `transformer.resblocks.<i>.ln_{1,2}`,
    and `ln_post`.
    """
    out = []
    for name, p in visual_encoder.named_parameters():
        # CLIP names LN modules `ln_pre`, `ln_post`, and `ln_1`/`ln_2` inside resblocks.
        if "ln_" in name:
            out.append((name, p))
    return out


def differentiable_dcbm_forward(
    clip_features: torch.Tensor, artifacts: dict, *,
    device: str | torch.device,
) -> torch.Tensor:
    """Mirror of `pipeline.propagate` math, but fully tensor-differentiable.

    The production `propagate` calls `scaler.transform(numpy)` which severs the
    gradient chain. Here we reimplement the scaler as a tensor op so SAR can
    backprop entropy(task logits) into the CLIP encoder's LN params.

    Returns task logits (N, C). Gradient flows back through clip_features.
    """
    centroids = artifacts["centroids"].to(device)
    head = artifacts["linear_head"].to(device)

    norms_sq_t = (centroids ** 2).sum(dim=1, keepdim=True).t()  # (1, K)
    raw = (clip_features @ centroids.t()) / norms_sq_t            # (N, K)
    concept_acts = torch.softmax(raw, dim=1)

    scaler = artifacts["scaler"]
    mean = torch.from_numpy(scaler.mean_).float().to(device)
    scale = torch.from_numpy(scaler.scale_).float().to(device)
    X = (concept_acts - mean) / scale
    return head(X)


class SARModel(nn.Module):
    """Frozen-except-LN CLIP visual encoder, paired with frozen DCBM artifacts.

    forward(images) → task logits (DCBM downstream).
    `ln_params()` exposes the only trainable parameters.
    """

    def __init__(self, clip_visual: nn.Module, dcbm_artifacts: dict, *,
                 device: str = "cuda"):
        super().__init__()
        # clip.load returns fp16 on GPU; cast to fp32 for stable LN gradients.
        self.visual = clip_visual.float().to(device)
        self.artifacts = dcbm_artifacts
        self.device = device

        # Freeze everything; selectively unfreeze LN.
        for p in self.visual.parameters():
            p.requires_grad = False
        for _, p in collect_ln_params(self.visual):
            p.requires_grad = True

    def ln_params(self) -> list[nn.Parameter]:
        return [p for _, p in collect_ln_params(self.visual)]

    def ln_state_dict(self) -> dict[str, torch.Tensor]:
        """Snapshot of LN tensors (CPU clones) for save/reset."""
        return {n: p.detach().cpu().clone()
                for n, p in collect_ln_params(self.visual)}

    def load_ln_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore LN tensors from a snapshot dict."""
        for n, p in collect_ln_params(self.visual):
            if n in state:
                p.data.copy_(state[n].to(p.device, p.dtype))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: preprocessed (N, 3, 224, 224) tensor on `self.device`.
        Returns task logits (N, C). Gradient flows through LN params."""
        features = self.visual(images.to(self.device).float())
        return differentiable_dcbm_forward(features, self.artifacts, device=self.device)
