"""SALF-CBM (Benou & Riklin Raviv, "Show and Tell", CVPR 2025, arXiv 2502.20134), implemented
from the paper (added 2026-10-03; the authors' training code is unreleased,
their inference code + one ImageNet ResNet-50 checkpoint are public).

Inference path (paper §3):
  backbone feature map  [B,D,h,w], kept spatial (ViT: patch tokens reshaped to the grid)
  resize                bilinear to the concept-map grid (paper: the 7x7 prompting grid)
  concept bottleneck    1x1 conv, no bias (W_c [M,D,1,1]) -> concept maps c(x) [B,M,H,W]
  spatial pooling       -> global concept activations c*(x) [B,M] (paper: "spatially pool";
                        operator unspecified)
  standardize           (c* - proj_mean) / proj_std (LF-CBM convention)
  final layer           sparse linear W_g [C,M] + b_g (GLM-SAGA, elastic net)

The two choices the paper leaves open, `map_size` and `pooling`, are constructor arguments
so the checkpoint-equivalence check (experiments/imagenet_salfcbm_equivalence) can identify
what the released model was trained with.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_pool(maps: torch.Tensor, how: str) -> torch.Tensor:
    """[B,M,H,W] -> [B,M]."""
    flat = maps.flatten(2)
    if how == "avg":
        return flat.mean(-1)
    if how == "max":
        return flat.max(-1).values
    if how == "softmax":                       # sum_hw softmax_hw(x) * x
        return (flat.softmax(-1) * flat).sum(-1)
    raise ValueError(how)


class SALFCBM(nn.Module):
    def __init__(self, W_c: torch.Tensor, W_g: torch.Tensor, b_g: torch.Tensor,
                 proj_mean: torch.Tensor, proj_std: torch.Tensor,
                 map_size: tuple[int, int] = (7, 7), pooling: str = "softmax"):
        super().__init__()
        self.register_buffer("W_c", W_c.reshape(W_c.shape[0], -1).float())   # [M,D]
        self.register_buffer("W_g", W_g.float())
        self.register_buffer("b_g", b_g.float())
        self.register_buffer("proj_mean", proj_mean.reshape(1, -1).float())
        self.register_buffer("proj_std", proj_std.reshape(1, -1).float())
        self.map_size, self.pooling = tuple(map_size), pooling

    def concept_maps(self, feat: torch.Tensor) -> torch.Tensor:
        """backbone feature map [B,D,h,w] -> concept maps [B,M,H,W]."""
        if tuple(feat.shape[-2:]) != self.map_size:
            feat = F.interpolate(feat, size=self.map_size, mode="bilinear", align_corners=False)
        return torch.einsum("bdhw,md->bmhw", feat, self.W_c)

    def forward(self, feat: torch.Tensor) -> dict:
        maps = self.concept_maps(feat)
        c = spatial_pool(maps, self.pooling)
        c_std = (c - self.proj_mean) / self.proj_std
        return {"logits": c_std @ self.W_g.t() + self.b_g, "concepts": c, "concepts_std": c_std, "maps": maps}
