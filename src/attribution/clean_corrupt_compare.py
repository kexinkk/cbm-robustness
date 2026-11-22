"""Side-by-side clean-vs-corrupted attribution helper for the RQ1.3 notebook
and the pilot_clean_corrupt_compare sweep.

Implements the v3 §4.1 stability metrics (cosine, top-q% IoU, argmax
displacement, L1) over per-(method, side, concept) 14×14 heatmaps.

Methods supported:
    "textspan_late"  — Gandelsman residual-stream decomposition aggregated
                       over layers [late_start, L-1]. Default canonical
                       per probe §1a (cf. PLAN §1a Day-1 outcome:
                       imagenet 0.217, cifar 0.090 on n=20/n=10 picks;
                       late-layer variant strictly dominates all-layer).
    "textspan_all"   — same decomposition, all 12 layers (proposal-fidelity
                       and ablation column).
    "occ"            — causal patch-occlusion (197 forwards per image).
                       Validator only; expensive — use sparingly.

Concept selection: top-K=5 by |contribution| on the CLEAN image. The same
concept set is tracked into the corrupted side (stability of the explanation
that originally supported the prediction, per decision v3 §4.1).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from attribution import GAEAttribution, TextSpanAttribution


# -----------------------------------------------------------------------------
# Constants — match decision v3 §4.1 default values.
# -----------------------------------------------------------------------------
DEFAULT_TOP_K = 5
DEFAULT_LATE_LAYER_START = 8
DEFAULT_IOU_Q = 0.25
DEFAULT_METHODS = ("textspan_late", "occ")
PATCH = 16
GRID = 14


# -----------------------------------------------------------------------------
# Stability scalars — apply per (method, concept_k).
# -----------------------------------------------------------------------------
def _minmax_01(h: torch.Tensor) -> torch.Tensor:
    m, M = float(h.min()), float(h.max())
    return (h - m) / (M - m) if M > m else h * 0.0


def stability_scalars(h_clean: torch.Tensor, h_corrupt: torch.Tensor,
                      *, iou_q: float = DEFAULT_IOU_Q) -> dict[str, float]:
    """Four v3 §4.1 metrics on a pair of 14×14 heatmaps.

    All metrics computed on min-max-normalised maps to make them comparable
    across methods that produce different output magnitudes (signed
    TextSpan contrib vs unsigned OCC |Δa|).
    """
    a = _minmax_01(h_clean)
    b = _minmax_01(h_corrupt)
    a_flat, b_flat = a.flatten().float(), b.flatten().float()

    # 1. Cosine similarity (overall shape).
    denom = (a_flat.norm() * b_flat.norm()).clamp(min=1e-12)
    cosine = float((a_flat @ b_flat) / denom)

    # 2. Top-q% patch-set IoU.
    n_top = max(1, int(round(iou_q * a.numel())))
    top_a = torch.zeros_like(a_flat, dtype=torch.bool)
    top_b = torch.zeros_like(b_flat, dtype=torch.bool)
    top_a[a_flat.topk(n_top).indices] = True
    top_b[b_flat.topk(n_top).indices] = True
    inter = int((top_a & top_b).sum())
    union = int((top_a | top_b).sum())
    iou = inter / union if union else 0.0

    # 3. Argmax patch displacement (L2 in 14×14 grid coordinates).
    a_argmax = divmod(int(a.argmax()), GRID)
    b_argmax = divmod(int(b.argmax()), GRID)
    displacement = float(((a_argmax[0] - b_argmax[0]) ** 2 +
                          (a_argmax[1] - b_argmax[1]) ** 2) ** 0.5)

    # 4. L1 (magnitude drift) — on min-max-normalised maps to be comparable
    # across methods.
    l1 = float((a - b).abs().mean())

    return {"cosine": cosine, "top_iou": iou,
            "argmax_displacement": displacement, "l1": l1}


# -----------------------------------------------------------------------------
# Top-K concept selection via contribution magnitude on the clean image.
# -----------------------------------------------------------------------------
def select_top_k_concepts(
    clip_emb_clean: torch.Tensor,
    centroids: torch.Tensor,
    norms_sq_t: torch.Tensor,
    head,
    scaler,
    k: int = DEFAULT_TOP_K,
) -> tuple[list[int], int]:
    """Return (top_k_indices, pred_idx) using the clean image's contributions."""
    raw_acts = (clip_emb_clean.float() @ centroids.t()) / norms_sq_t
    a = torch.softmax(raw_acts, dim=1).detach().cpu().numpy()[0]
    X = scaler.transform(a[None, :])[0]
    with torch.no_grad():
        logits = head(torch.tensor(X[None, :], dtype=torch.float32, device=clip_emb_clean.device))
    pred = int(logits.argmax(dim=-1).item())
    W = head.linear.weight.detach().cpu().numpy()
    contrib = W[pred] * X
    order = np.argsort(np.abs(contrib))[::-1]
    return [int(i) for i in order[:k]], pred


# -----------------------------------------------------------------------------
# Method dispatchers — each returns a 14×14 heatmap for one (image, concept).
# -----------------------------------------------------------------------------
@dataclass
class _ImageCache:
    """Pre-computed per-image artifacts to avoid recomputing per concept."""
    x: torch.Tensor                   # (1, 3, 224, 224) preprocessed
    x_dev: torch.Tensor               # same, on device + right dtype
    ts_decomp_all: object = None      # TextSpanDecomposition (cached lazily)
    occ_acts: torch.Tensor = None     # (197, K) cached lazily


def _heatmap_textspan(
    cache: _ImageCache, ts_attr: TextSpanAttribution, concept_idx: int,
    *, late_start: int | None = None,
) -> torch.Tensor:
    """TextSpan heatmap; `late_start` selects "late layers only" aggregation."""
    if cache.ts_decomp_all is None:
        cache.ts_decomp_all = ts_attr.decompose(cache.x)
    layers = None
    if late_start is not None:
        L = cache.ts_decomp_all.per_patch_contrib.shape[0]
        layers = list(range(late_start, L))
    return ts_attr.heatmap_for_concept(cache.ts_decomp_all, concept_idx, layers=layers)


def _heatmap_occ(
    cache: _ImageCache, model, centroids: torch.Tensor, norms_sq_t: torch.Tensor,
    concept_idx: int, *, device: str,
) -> torch.Tensor:
    """Causal-occlusion heatmap; expensive (197 forwards)."""
    if cache.occ_acts is None:
        cache.occ_acts = _occlusion_activations(model, cache.x, centroids,
                                                norms_sq_t, device=device)
    baseline = cache.occ_acts[0, concept_idx]
    delta = (cache.occ_acts[1:, concept_idx] - baseline).abs()  # (196,)
    return delta.reshape(GRID, GRID)


@torch.no_grad()
def _occlusion_activations(model, preprocessed: torch.Tensor, centroids: torch.Tensor,
                           norms_sq_t: torch.Tensor, *, device: str,
                           batch_chunk: int = 64) -> torch.Tensor:
    """Mirror of run_occlusion_probe._occlusion_activations — 197 forwards."""
    dtype = model.visual.conv1.weight.dtype
    base = preprocessed.to(device=device, dtype=dtype)
    all_inputs = base.repeat(GRID * GRID + 1, 1, 1, 1)
    for i in range(GRID):
        for j in range(GRID):
            r = i * GRID + j + 1
            all_inputs[r, :, i * PATCH:(i + 1) * PATCH, j * PATCH:(j + 1) * PATCH] = 0.0
    acts_chunks = []
    for s in range(0, all_inputs.shape[0], batch_chunk):
        z = model.encode_image(all_inputs[s:s + batch_chunk]).float()
        raw = (z @ centroids.t()) / norms_sq_t
        acts_chunks.append(torch.softmax(raw, dim=1).cpu())
    return torch.cat(acts_chunks, dim=0)


# -----------------------------------------------------------------------------
# Top-level helper — what the notebook + pilot sweep call.
# -----------------------------------------------------------------------------
def compare_pair(
    *,
    clean_pil: Image.Image,
    corrupt_pil: Image.Image,
    model,
    preprocess,
    centroids: torch.Tensor,
    head,
    scaler,
    device: str,
    methods: Sequence[str] = DEFAULT_METHODS,
    top_k: int = DEFAULT_TOP_K,
    late_start: int = DEFAULT_LATE_LAYER_START,
    iou_q: float = DEFAULT_IOU_Q,
) -> dict:
    """Run the attribution + stability suite for one (clean, corrupt) image pair.

    Returns a dict::

        {
            "concepts": {"top_k": [k1, ..., k5], "pred_clean": int, "pred_corrupt": int},
            "heatmaps": {(method, side, k): (14, 14) Tensor},   # min-max-normalised on read
            "stability": {(method, k): {cosine, top_iou, argmax_displacement, l1}},
            "method_means": {method: {cosine, top_iou, argmax_displacement, l1}},  # mean over top_k
            "diagnostics": {ts_smoke_recon_l1: float}            # smoke on clean only
        }

    Concept set is selected from the *clean* image's |contribution| and tracked
    into the corrupted side (decision v3 §4.1).
    """
    norms_sq_t = (centroids ** 2).sum(dim=1, keepdim=True).t()
    dtype = model.visual.conv1.weight.dtype

    # ----- 1. Preprocess both sides + identify pred classes -----
    x_clean = preprocess(clean_pil).unsqueeze(0)
    x_corrupt = preprocess(corrupt_pil).unsqueeze(0)
    x_clean_dev = x_clean.to(device, dtype=dtype)
    x_corrupt_dev = x_corrupt.to(device, dtype=dtype)
    cache_clean = _ImageCache(x=x_clean, x_dev=x_clean_dev)
    cache_corrupt = _ImageCache(x=x_corrupt, x_dev=x_corrupt_dev)

    with torch.no_grad():
        clip_emb_clean = model.encode_image(x_clean_dev).float().detach()
        clip_emb_corrupt = model.encode_image(x_corrupt_dev).float().detach()

    top_k_concepts, pred_clean = select_top_k_concepts(
        clip_emb_clean, centroids, norms_sq_t, head, scaler, k=top_k,
    )
    raw_acts_corrupt = (clip_emb_corrupt @ centroids.t()) / norms_sq_t
    a_corrupt = torch.softmax(raw_acts_corrupt, dim=1).detach().cpu().numpy()[0]
    X_corrupt = scaler.transform(a_corrupt[None, :])[0]
    with torch.no_grad():
        logits_corrupt = head(torch.tensor(X_corrupt[None, :], dtype=torch.float32, device=device))
    pred_corrupt = int(logits_corrupt.argmax(dim=-1).item())

    # ----- 2. Attribution objects (instantiate once per side) -----
    needs_textspan = any(m.startswith("textspan") for m in methods)
    ts_attr = TextSpanAttribution(model, centroids, device=device) if needs_textspan else None
    diagnostics: dict[str, float] = {}

    heatmaps: dict[tuple[str, str, int], torch.Tensor] = {}
    try:
        for method in methods:
            for side, cache in (("clean", cache_clean), ("corrupt", cache_corrupt)):
                for k in top_k_concepts:
                    if method == "textspan_late":
                        h = _heatmap_textspan(cache, ts_attr, k, late_start=late_start)
                    elif method == "textspan_all":
                        h = _heatmap_textspan(cache, ts_attr, k, late_start=None)
                    elif method == "occ":
                        h = _heatmap_occ(cache, model, centroids, norms_sq_t, k, device=device)
                    else:
                        raise ValueError(f"unknown method: {method}")
                    heatmaps[(method, side, k)] = h.detach().cpu()

        # ----- 3. TextSpan smoke (clean side only) -----
        if ts_attr is not None and cache_clean.ts_decomp_all is not None:
            recon = ts_attr.concept_activation_from_decomp(
                cache_clean.ts_decomp_all, top_k_concepts[0])
            true = float(((clip_emb_clean @ centroids.t()) / norms_sq_t)[0, top_k_concepts[0]].item())
            diagnostics["ts_smoke_recon_l1"] = abs(recon - true)
    finally:
        if ts_attr is not None:
            ts_attr.close()

    # ----- 4. Stability scalars -----
    stability: dict[tuple[str, int], dict[str, float]] = {}
    for method in methods:
        for k in top_k_concepts:
            h_c = heatmaps[(method, "clean", k)]
            h_x = heatmaps[(method, "corrupt", k)]
            stability[(method, k)] = stability_scalars(h_c, h_x, iou_q=iou_q)

    method_means: dict[str, dict[str, float]] = {}
    for method in methods:
        rows = [stability[(method, k)] for k in top_k_concepts]
        method_means[method] = {
            field: float(np.mean([r[field] for r in rows]))
            for field in ("cosine", "top_iou", "argmax_displacement", "l1")
        }

    return {
        "concepts": {
            "top_k": top_k_concepts,
            "pred_clean": pred_clean,
            "pred_corrupt": pred_corrupt,
        },
        "heatmaps": heatmaps,
        "stability": stability,
        "method_means": method_means,
        "diagnostics": diagnostics,
    }
