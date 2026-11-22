"""GAE (Generic Attention Explainability) transformer attribution.

Reference:
    Chefer, Gur & Wolf (CVPR 2021) — "Transformer Interpretability Beyond
    Attention Visualization."
    Chefer, Gur & Wolf (ICCV 2021) — "Generic Attention-model Explainability
    for Interpreting Bi-Modal and Encoder-Decoder Transformers" (GAE).

Algorithm (simplified GAE for self-attention only — adequate for CLIP ViT):

    R = I  (T × T identity, T = 197 for ViT-B/16)
    for each transformer block l in forward order:
        A^(l)  ← attention weights, shape (B, H, T, T)        (forward pass)
        ∇A^(l) ← gradient of target wrt A^(l), same shape    (backward pass)
        Ā^(l) = (∇A^(l) ⊙ A^(l)).clamp(min=0).mean(head=H)   shape (B, T, T)
        R ← R + Ā^(l) @ R                                    shape (B, T, T)
    relevance per patch = R[CLS=0, 1:].reshape(14, 14)

Why this beats classical GradCAM on ViT (PLAN §1.1, validated 2026-05-10):
    Classical GradCAM patch-averages the gradient per channel — collapses
    cross-patch variation that carries the attribution signal in transformers.
    GAE propagates relevance through the actual attention pathways layer-by-
    layer; the attention weights themselves are the spatial-routing structure.

Implementation notes:
    - PyTorch's nn.MultiheadAttention returns the attention-weights tensor as
      a side-channel output that is NOT part of the backward chain for the
      attn_output tensor. So `weights.retain_grad()` on the returned tensor
      yields `weights.grad is None` after backward. To get usable gradients
      we manually re-implement the attention forward inline (using the same
      in_proj/out_proj weights from `block.attn`) so the weights tensor is
      explicitly used in `bmm(weights, v)` and therefore in the chain.
    - close() restores the original block.attention methods (important — the
      monkeypatch persists on the model otherwise, breaking later normal forwards).
"""

from __future__ import annotations

import math
from typing import Callable

import torch


class GAEAttribution:
    """GAE-method transformer attribution against DCBM concept activations.

    Usage mirrors DCBMGradCAM:

        attr = GAEAttribution(clip_model, centroids, device='cuda')
        heatmap_14 = attr(image_tensor, concept_idx=42)
        heatmap_224 = attr.upsample(heatmap_14)
        attr.close()  # CRITICAL — restores original CLIP block methods

    Or as a one-shot via `gae_attribution(...)` below.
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

        self.attn_weights: list[torch.Tensor] = []
        self._restore: list[tuple] = []
        self._patch_blocks()

    # ---------------------------------------------------------------- patches
    def _patch_blocks(self) -> None:
        """Replace each block.attention with a manual MHA that puts the
        attention-weights tensor explicitly in the backward chain.

        Uses the existing block.attn module's in_proj_weight / in_proj_bias /
        out_proj parameters; equivalent forward, just exposes attn_weights as
        a non-detached node.
        """
        for block in self.visual.transformer.resblocks:
            original = block.attention
            self._restore.append((block, original))

            def make_patched(blk):
                def patched(x: torch.Tensor) -> torch.Tensor:
                    attn_mask = blk.attn_mask
                    if attn_mask is not None:
                        attn_mask = attn_mask.to(dtype=x.dtype, device=x.device)
                    out, weights = _mha_forward_capture(
                        blk.attn, x, attn_mask=attn_mask,
                    )
                    weights.retain_grad()
                    self.attn_weights.append(weights)
                    return out
                return patched

            block.attention = make_patched(block)

    def close(self) -> None:
        """Restore the original block.attention methods. Always call when done."""
        for block, original in self._restore:
            block.attention = original
        self._restore.clear()
        self.attn_weights.clear()

    # ---------------------------------------------------------------- main
    def __call__(
        self,
        image_tensor: torch.Tensor,
        *,
        concept_idx: int | None = None,
        target: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute the (14, 14) GAE relevance map.

        Args:
            image_tensor: (1, 3, 224, 224) CLIP-preprocessed input.
            concept_idx: 0-based index into centroid bank (concept-attribution).
            target: callable(z) -> scalar tensor (class-score baseline).

        Exactly one of concept_idx / target must be supplied.
        """
        if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
            raise ValueError(f"image_tensor must be (1,3,H,W); got {tuple(image_tensor.shape)}")
        if image_tensor.shape[0] != 1:
            raise NotImplementedError("batch > 1 not supported")
        if (concept_idx is None) == (target is None):
            raise ValueError("supply exactly one of concept_idx | target")

        self.attn_weights.clear()
        self.model.zero_grad()

        z = self.visual(image_tensor.to(self.device).type(self.visual.conv1.weight.dtype))
        z = z.float()

        if concept_idx is not None:
            c_k = self.centroids[concept_idx]
            norm_sq_k = self.norms_sq[concept_idx]
            scalar = ((z @ c_k) / norm_sq_k).squeeze()
        else:
            scalar = target(z).squeeze()

        scalar.backward()

        if not self.attn_weights:
            raise RuntimeError("no attention weights captured — patch may have failed")

        # Initialize R = I.
        T = self.attn_weights[0].shape[-1]   # 197 for ViT-B/16 at 224×224
        device = self.attn_weights[0].device
        R = torch.eye(T, device=device).unsqueeze(0).float()  # (1, T, T)

        for A in self.attn_weights:
            # A shape: (B=1, H, T, T); A.grad: same shape after fix.
            grad = A.grad
            if grad is None:
                continue
            A_bar = (grad * A).clamp(min=0).mean(dim=1).float()  # (1, T, T)
            R = R + torch.bmm(A_bar, R)

        # Surface diagnostic: number of layers that contributed (had non-None grad).
        self.last_n_layers_with_grad = sum(1 for A in self.attn_weights if A.grad is not None)

        # Take CLS row (index 0); patch tokens are indices 1..T-1.
        cls_relevance = R[0, 0, 1:]                  # (196,)
        cam = cls_relevance.view(14, 14).detach().cpu()
        return cam

    # ---------------------------------------------------------------- utility
    @staticmethod
    def upsample(cam: torch.Tensor, size: int = 224) -> torch.Tensor:
        """Bilinear upsample to (size, size); min-max normalise to [0, 1]."""
        x = cam[None, None, :, :].float()
        up = torch.nn.functional.interpolate(x, size=(size, size),
                                             mode="bilinear", align_corners=False)
        up = up[0, 0]
        m, M = float(up.min()), float(up.max())
        if M > m:
            up = (up - m) / (M - m)
        return up


def gae_attribution(
    image_tensor: torch.Tensor,
    *,
    concept_idx: int | None = None,
    target: Callable[[torch.Tensor], torch.Tensor] | None = None,
    clip_model,
    centroids: torch.Tensor,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """One-shot functional wrapper. For repeated use prefer the class form
    (avoids re-patching/unpatching all blocks per call)."""
    attr = GAEAttribution(clip_model, centroids, device=device)
    try:
        return attr(image_tensor, concept_idx=concept_idx, target=target)
    finally:
        attr.close()


# -----------------------------------------------------------------------------
# Manual MHA forward — re-implements nn.MultiheadAttention so the attention
# weights tensor is on the autograd path (used in `bmm(weights, v)` directly,
# rather than emitted as a side-channel detached from the output chain).
# Equivalent numerics to nn.MultiheadAttention with same in_proj/out_proj.
# -----------------------------------------------------------------------------
def _mha_forward_capture(
    mha: torch.nn.MultiheadAttention,
    x: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-attention forward that returns (output, attn_weights) with
    attn_weights as a non-detached node in the autograd chain.

    Args:
        mha: an nn.MultiheadAttention module (CLIP uses one per block).
        x: input shape (T, B, D) — CLIP's seq-first convention.
        attn_mask: optional (T, T) additive mask.

    Returns:
        out:          (T, B, D) attention output.
        attn_weights: (B, H, T, T) per-head softmax weights, autograd-tracked.
    """
    if not mha._qkv_same_embed_dim:
        raise NotImplementedError("non-shared QKV not supported in pilot")
    T, B, D = x.shape
    H = mha.num_heads
    Dh = D // H
    scale = 1.0 / math.sqrt(Dh)

    # In-projection: (T, B, D) -> (T, B, 3*D) -> q, k, v each (T, B, D).
    qkv = torch.nn.functional.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)

    # Reshape to (B, H, T, Dh): per-head layout, used directly in matmul so the
    # (B, H, T, T) attention tensor is itself a backward-chain node (not a view
    # of a flat-merged tensor — retain_grad on a view loses the gradient).
    def _bht(t: torch.Tensor) -> torch.Tensor:
        return t.view(T, B, H, Dh).permute(1, 2, 0, 3).contiguous()  # (B, H, T, Dh)
    q, k, v = _bht(q), _bht(k), _bht(v)

    # Scores (B, H, T, T) and softmax along last dim.
    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    if attn_mask is not None:
        # CLIP attn_mask shape (T, T); broadcast over B, H.
        scores = scores + attn_mask
    attn_weights = torch.softmax(scores, dim=-1)  # (B, H, T, T) — in chain

    # Apply weights to V — keeps attn_weights as a backward-chain node.
    attn_out = torch.matmul(attn_weights, v)  # (B, H, T, Dh)

    # Reshape (B, H, T, Dh) -> (T, B, D) -> out projection.
    attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(T, B, D)
    out = torch.nn.functional.linear(attn_out, mha.out_proj.weight, mha.out_proj.bias)

    return out, attn_weights
