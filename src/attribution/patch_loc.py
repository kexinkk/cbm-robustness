"""Per-patch concept-activation localization for the DCBM pipeline.

Computes a (14, 14) localization map per (image, concept_idx) by treating each
ViT patch token as if it were the CLS — applying CLIP's frozen ln_post + proj
to obtain a 512-d per-patch feature, then dotting with the centroid c_k:

    a_k(p) = ReLU( ⟨ ln_post(x_p) @ proj , c_k ⟩ / ‖c_k‖² )

where x_p is the p-th patch token at the last transformer block. No gradients,
no extra parameters, no training — purely uses the deployed pipeline's frozen
weights at non-CLS token positions.

Inspired by SL-CBM (arxiv 2601.12804 "Semantic Locality in Concept Bottleneck
Models") which *learns* a 1×1 conv on patch tokens to predict concept
activations. We adapt as a parameter-free probe: the centroid bank
C ∈ R^{K×512} acts as the "1×1 conv" applied to per-patch CLIP-projected
features. Diagnostic only — does not modify the deployed inference path
(CLIP CLS → frozen bank → linear).

Why this avoids the gradient-attribution failure mode (validated 2026-05-10):
    GradCAM/GAE on transformers attribute via gradient × attention; the per-
    concept gradient signal is weak relative to the CLS attention pattern, so
    the heatmap tracks image saliency, not concept location. PatchLocalization
    sidesteps gradients entirely and reads the per-patch concept signal
    directly from the model's own forward computation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class PatchLocalization:
    """Parameter-free per-patch concept-activation localization.

    Usage mirrors DCBMGradCAM / GAEAttribution:

        loc = PatchLocalization(clip_model, centroids, device='cuda')
        heatmap_14 = loc(image_tensor, concept_idx=42)
        heatmap_224 = loc.upsample(heatmap_14)
        loc.close()                  # no-op; included for API parity
    """

    def __init__(
        self,
        clip_model,
        centroids: torch.Tensor,
        *,
        device: str | torch.device = "cuda",
    ):
        self.model = clip_model
        self.visual = clip_model.visual
        self.device = device
        self.centroids = centroids.to(device).float()
        self.norms_sq = (self.centroids ** 2).sum(dim=1)

    @torch.no_grad()
    def _all_token_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Run CLIP visual forward, returning ALL token features in 512-d space.

        Mirrors `clip.model.VisionTransformer.forward` but applies ln_post + proj
        to every token (not only x[:, 0, :]). Output shape (B, 1+P, 512).
        """
        v = self.visual
        x = image_tensor.to(self.device).type(v.conv1.weight.dtype)
        x = v.conv1(x)                                                   # (B, D, h, w)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)        # (B, P, D)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device,
        )
        x = torch.cat([cls, x], dim=1)                                    # (B, 1+P, D)
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)                                            # (1+P, B, D)
        x = v.transformer(x)
        x = x.permute(1, 0, 2)                                            # (B, 1+P, D)
        x = v.ln_post(x)                                                  # all tokens
        if v.proj is not None:
            x = x @ v.proj                                                # (B, 1+P, 512)
        return x.float()

    @torch.no_grad()
    def __call__(
        self,
        image_tensor: torch.Tensor,
        *,
        concept_idx: int,
    ) -> torch.Tensor:
        """Compute the (14, 14) per-patch concept-activation map (post-ReLU)."""
        if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
            raise ValueError(f"image_tensor must be (1,3,H,W); got {tuple(image_tensor.shape)}")
        if image_tensor.shape[0] != 1:
            raise NotImplementedError("batch > 1 not supported")
        all_features = self._all_token_features(image_tensor)             # (1, 197, 512)
        patch_features = all_features[0, 1:, :]                           # (196, 512)
        c_k = self.centroids[concept_idx]
        norm_sq_k = self.norms_sq[concept_idx]
        scores = (patch_features @ c_k) / norm_sq_k                       # (196,)
        # ReLU surfaces patches with positive concept-k support; matches the
        # GradCAM / GradInput conventions for apples-to-apples comparison.
        # Raw signed scores are available via `_all_token_features` if needed.
        cam = F.relu(scores).view(14, 14).detach().cpu()
        return cam

    @staticmethod
    def upsample(cam: torch.Tensor, size: int = 224) -> torch.Tensor:
        """Bilinear upsample to (size, size); min-max normalise to [0, 1]."""
        x = cam[None, None, :, :].float()
        up = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        up = up[0, 0]
        m, M = float(up.min()), float(up.max())
        if M > m:
            up = (up - m) / (M - m)
        return up

    def close(self) -> None:
        """No-op (no hooks). Provided for API parity with DCBMGradCAM/GAEAttribution."""
        pass
