"""Spatial concept attribution and localization for the six CBMs (RQ3).

Layout:
    legrad_clip.py           LeGrad for OpenAI CLIP ViTs along any direction in the joint space.
    gradcam.py               GradCAM on CLIP ViT-B/16 against DCBM concept activations
                             (gradcam / gradinput / abs_gradinput aggregation).
    gae.py                   GAE (Chefer et al. 2021) transformer attribution.
    textspan.py              per-(layer, head, patch) direct contribution to the CLS output.
    patch_loc.py             per-patch concept-activation maps for DCBM.
    localization.py          localization / stability metrics for 14x14 concept maps.
    grid.py                  2x2 distractor-grid composition and quadrant geometry.
    clean_corrupt_compare.py clean-vs-corrupted attribution comparison and stability metrics.
"""
from attribution.gae import GAEAttribution, gae_attribution
from attribution.gradcam import DCBMGradCAM, dcbm_gradcam
from attribution.grid import (
    QUADRANTS,
    compose_grid,
    distractor_quadrant,
    pick_target_quadrant,
    quadrant_patch_slice,
    quadrant_pixel_region,
    render_grid_with_outline,
    sample_distractors,
)
from attribution.patch_loc import PatchLocalization
from attribution.textspan import TextSpanAttribution, TextSpanDecomposition

__all__ = [
    "DCBMGradCAM", "dcbm_gradcam",
    "GAEAttribution", "gae_attribution",
    "PatchLocalization",
    "QUADRANTS",
    "TextSpanAttribution", "TextSpanDecomposition",
    "compose_grid", "render_grid_with_outline",
    "pick_target_quadrant", "sample_distractors",
    "quadrant_pixel_region", "quadrant_patch_slice", "distractor_quadrant",
]
