"""Phase 5 Track C — SAR (Sharpness-Aware Reliable TTA, Niu et al. ICLR 2023).

Adapts CLIP ViT-B/16's LayerNorm γ/β parameters (52 tensors, ~40k params total)
via entropy minimization on downstream DCBM task logits. SAM optimizer for
sharpness awareness; reliable sample selection filters out high-entropy
(uncertain) samples that would inject noise into the adaptation gradient.

Source-free (no labels, no source statistics — only test-image entropy).
Stage-1 intervention point (encoder), distinct from CSA/S2 (stage 2) and
LPA/S3 (stage 3).
"""
from recovery.sar.model import (
    SARModel,
    collect_ln_params,
    differentiable_dcbm_forward,
)
from recovery.sar.sar_adapt import (
    sar_adapt_cell,
    softmax_entropy,
)

__all__ = [
    "SARModel", "collect_ln_params", "differentiable_dcbm_forward",
    "sar_adapt_cell", "softmax_entropy",
]
