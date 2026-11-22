"""Per-concept corruption-robustness leaderboard primitives.

Replaces an earlier TextSpan-heatmap leaderboard (not released), whose
heatmaps were not stable enough to rank concepts.
Where ``metrics/concept_stats`` reduces a ``(N, K)`` activation matrix
*over concepts* (one stability number per image), this module reduces
*over images* (one robustness number per concept), which is the axis a
"which concepts survive corruption" leaderboard needs.

Forward-path levels (verified in ``pipeline.py::propagate``):

    L1  raw          = (z @ Cᵀ) / ‖C‖²        signed score  (pre-softmax)
    L2  concept_acts = softmax_K(raw)          K-simplex     (post-softmax, cached)
    L3  ã           = scaler.transform(L2)     head input
    L4  φ_k          = W[ĉ,k]·ã_k              logit contribution

Coverage (per §6.6 of the decision doc):
    * ``top1_shift_per_concept`` — argmax only → **all 10×5 cells** on disk.
    * everything else needs full L2 → the **5 severity-5 cells** dumped with
      ``--dump-stage-tensors`` (PoC), or a GPU re-dump for full coverage.

Rank-based metrics (shift, retention, rank-drift) are invariant to the
pre/post-softmax choice (softmax is monotonic), so they are computed on the
cached L2 and equal the L1 result. Magnitude is reported only via L4
contribution drift, never raw L2 magnitude (confounded by the softmax
"temperature" that global ‖z‖ change induces — decision doc §6.3).
"""

from __future__ import annotations

import torch


def _topk_mask(acts: torch.Tensor, k: int, *, largest: bool = True) -> torch.Tensor:
    """Boolean ``(N, K)`` mask of each row's top-``k`` (or bottom-``k``) columns."""
    if acts.ndim != 2:
        raise ValueError(f"expected (N, K), got {tuple(acts.shape)}")
    idx = acts.topk(k, dim=-1, largest=largest).indices
    mask = torch.zeros_like(acts, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask


def ratio(numer: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Per-concept ``numer / support`` with NaN where support is 0.

    Public so the runner can finalize a rate after summing counts across
    cells (per-family / global aggregation).
    """
    out = torch.full_like(support, float("nan"), dtype=torch.float32)
    nz = support > 0
    out[nz] = numer[nz].float() / support[nz].float()
    return out


def top1_shift_per_concept(
    clean_top1: torch.Tensor, corrupt_top1: torch.Tensor, num_concepts: int
) -> dict:
    """Per-concept top-1 **shift** rate (full 10×5 coverage; argmax-only).

    For each concept ``k``: among images whose clean top-1 concept is ``k``,
    the fraction whose corrupt top-1 concept is no longer ``k``. High shift =
    fragile dominant concept. "shift" (graded corruption), not "flip"
    (perturbation) — matches ``argmax_shift_fraction``.

    Args:
        clean_top1:   ``(N,)`` long — clean argmax concept index per image.
        corrupt_top1: ``(N,)`` long — corrupt argmax concept index per image.
        num_concepts: ``K``.

    Returns:
        ``{"shift_rate": (K,) float [NaN where support 0],
           "shift_count": (K,) long, "support": (K,) long}`` —
        support = #images with clean top-1 == k. Counts are returned so the
        runner can sum across cells before finalizing a rate (``ratio``).
    """
    if clean_top1.shape != corrupt_top1.shape:
        raise ValueError(
            f"shape mismatch: {tuple(clean_top1.shape)} vs {tuple(corrupt_top1.shape)}"
        )
    support = torch.bincount(clean_top1, minlength=num_concepts)
    shifted = clean_top1[clean_top1 != corrupt_top1]
    shift_count = torch.bincount(shifted, minlength=num_concepts)
    return {
        "shift_rate": ratio(shift_count, support),
        "shift_count": shift_count,
        "support": support,
    }


def retention_per_concept(
    clean_acts: torch.Tensor, corrupt_acts: torch.Tensor, k: int = 5
) -> dict:
    """Per-concept **retention@k**: ``P(k ∈ topK corrupt | k ∈ topK clean)``.

    "of the images this concept helped explain, how often does it stay
    salient under corruption." Catches the *erased* (false-negative)
    failure mode. Needs full L2 (5-cell PoC unless re-dumped).

    Returns:
        ``{"retention": (K,) float, "retained_count": (K,) long,
           "support": (K,) long}`` — support = #images with k in the clean top-k.
    """
    if clean_acts.shape != corrupt_acts.shape:
        raise ValueError(
            f"shape mismatch: {tuple(clean_acts.shape)} vs {tuple(corrupt_acts.shape)}"
        )
    clean_top = _topk_mask(clean_acts, k)
    corrupt_top = _topk_mask(corrupt_acts, k)
    support = clean_top.sum(dim=0)
    retained = (clean_top & corrupt_top).sum(dim=0)
    return {
        "retention": ratio(retained, support),
        "retained_count": retained,
        "support": support,
    }


def intrusion_per_concept(
    clean_acts: torch.Tensor,
    corrupt_acts: torch.Tensor,
    k: int = 5,
    bottom_k: int | None = None,
) -> dict:
    """Per-concept **intrusion@k**: a corruption *fabricates* the concept.

    Default (``bottom_k=None``) = ``P(k ∈ topK corrupt | k ∉ topK clean)`` — the
    concept was **not** salient on the clean image yet enters the corrupt top-k
    (the activation-space echo of the §4.1 ``patas`` blank→lit finding). This
    "newly-entering" conditioning is the right fabrication signal under DCBM's
    peaked 2048-way concept softmax, where a *strict* bottom-k set is a sea of
    near-zero ties and yields a degenerate all-zero metric. Pass an int
    ``bottom_k`` to instead condition on the clean bottom-``bottom_k`` (e.g.
    bottom-half) if a stricter "genuinely absent" floor is wanted.

    The complement of retention: a robust concept has high retention AND low
    intrusion. Base-rate note — concepts that are often top-k unconditionally
    intrude more, so read intrusion next to the concept's clean top-k support.

    Returns:
        ``{"intrusion": (K,) float, "intruded_count": (K,) long,
           "support": (K,) long}`` — support = #images in the conditioning set.
    """
    if clean_acts.shape != corrupt_acts.shape:
        raise ValueError(
            f"shape mismatch: {tuple(clean_acts.shape)} vs {tuple(corrupt_acts.shape)}"
        )
    if bottom_k is None:
        cond = ~_topk_mask(clean_acts, k)  # not salient clean → fabrication base
    else:
        cond = _topk_mask(clean_acts, bottom_k, largest=False)
    corrupt_top = _topk_mask(corrupt_acts, k)
    support = cond.sum(dim=0)
    intruded = (cond & corrupt_top).sum(dim=0)
    return {
        "intrusion": ratio(intruded, support),
        "intruded_count": intruded,
        "support": support,
    }


def rank_drift_per_concept(
    clean_acts: torch.Tensor, corrupt_acts: torch.Tensor
) -> dict:
    """Per-concept signed mean rank change (full L2; 5-cell PoC).

    Rank 0 = least activated, ``K-1`` = most. Signed drift > 0 means the
    concept tends to climb under corruption (over-firing); < 0 means it
    fades. Scale-invariant (rank-based), so unaffected by the softmax
    temperature confound.

    Returns:
        ``{"rank_drift": (K,) float (mean signed Δrank),
           "rank_drift_abs": (K,) float (mean |Δrank|), "n": int}`` — ``n`` is
        the image count, for support-weighted aggregation across cells.
    """
    if clean_acts.shape != corrupt_acts.shape:
        raise ValueError(
            f"shape mismatch: {tuple(clean_acts.shape)} vs {tuple(corrupt_acts.shape)}"
        )
    rc = clean_acts.argsort(dim=-1).argsort(dim=-1).float()
    rp = corrupt_acts.argsort(dim=-1).argsort(dim=-1).float()
    delta = rp - rc
    return {
        "rank_drift": delta.mean(dim=0),
        "rank_drift_abs": delta.abs().mean(dim=0),
        "n": int(clean_acts.shape[0]),
    }


def contribution_drift_per_concept(
    clean_acts: torch.Tensor,
    corrupt_acts: torch.Tensor,
    pred_class: torch.Tensor,
    scaler_mean: torch.Tensor,
    scaler_scale: torch.Tensor,
    head_weight: torch.Tensor,
) -> dict:
    """Per-concept **L4 contribution drift** — the decision-relevant magnitude.

    ``φ_{i,k} = W[ĉ_i, k] · (a_{i,k} − μ_k) / σ_k`` is concept k's additive
    contribution to image i's logit for class ``ĉ_i`` (``logit_ĉ = Σ_k φ_k + b``).
    We reference each image's **clean** predicted class ``ĉ_i`` so the metric
    reads as "how much did the evidence toward the clean decision move." This
    is the only magnitude we headline (decision doc §6.2) — raw L2 magnitude
    is dropped as confounded.

    Args:
        clean_acts:   ``(N, K)`` L2 (post-softmax).
        corrupt_acts: ``(N, K)`` L2.
        pred_class:   ``(N,)`` long — clean predicted class per image (ĉ).
        scaler_mean:  ``(K,)`` StandardScaler ``mean_``.
        scaler_scale: ``(K,)`` StandardScaler ``scale_``.
        head_weight:  ``(C, K)`` linear-head weight.

    Returns:
        ``{"phi_drift": (K,) float, "n": int}`` — mean over images of
        ``|φ_corrupt − φ_clean|``; ``n`` for support-weighted aggregation.
    """
    if clean_acts.shape != corrupt_acts.shape:
        raise ValueError(
            f"shape mismatch: {tuple(clean_acts.shape)} vs {tuple(corrupt_acts.shape)}"
        )
    w = head_weight[pred_class]  # (N, K) — per-image weight row for its class
    scale = scaler_scale.clamp_min(1e-12)
    phi_clean = w * (clean_acts - scaler_mean) / scale
    phi_corrupt = w * (corrupt_acts - scaler_mean) / scale
    return {
        "phi_drift": (phi_corrupt - phi_clean).abs().mean(dim=0),
        "n": int(clean_acts.shape[0]),
    }
