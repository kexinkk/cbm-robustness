"""Build control banks for the random-bank functionality probe.

Four bank kinds (plan §2):

  real             curated SAM2-segcrop K-means centroids (the actual DCBM)
  random_clip      K random *training-image* CLIP embeddings as "centroids"
                   — on the CLIP manifold but uncurated
  random_gaussian  K iid Gaussian directions, **norm-matched** to real centroids
                   — any random projection
  raw              no bank — signals the caller to fit the head directly on the
                   512-d CLIP embedding (returns None)

Norm-matching (random_gaussian) is load-bearing: softmax sharpness over the bank
logits depends on ‖C‖, so a random bank with the wrong norm distribution gets a
different effective temperature and the comparison stops being a bank-*content*
test (plan §2 confound + §7 risk 3). We match the real per-centroid norm
distribution exactly (shuffled assignment to random directions).
"""
from __future__ import annotations

import torch

BANK_KINDS = ("real", "random_clip", "random_gaussian", "raw")


def build_control_bank(
    kind: str,
    *,
    real_centroids: torch.Tensor,   # (K, D) — the curated bank
    train_emb: torch.Tensor,        # (N_train, D) — pool for random_clip
    seed: int,
) -> torch.Tensor | None:
    """Return a (K, D) control bank, or None for the no-bank ('raw') condition.

    `seed` selects the random directions (random_clip / random_gaussian); ignored
    for deterministic kinds (real / raw).
    """
    if kind not in BANK_KINDS:
        raise ValueError(f"unknown bank kind {kind!r}; expected {BANK_KINDS}")

    real_centroids = real_centroids.float()
    K, D = real_centroids.shape

    if kind == "real":
        return real_centroids.clone()

    if kind == "raw":
        return None

    g = torch.Generator().manual_seed(int(seed))

    if kind == "random_clip":
        if train_emb.shape[0] < K:
            raise ValueError(
                f"need ≥K={K} train embeddings to sample random_clip bank; "
                f"have {train_emb.shape[0]}"
            )
        idx = torch.randperm(train_emb.shape[0], generator=g)[:K]
        return train_emb[idx].clone().float()

    # random_gaussian — iid directions, norm-matched to real centroids.
    C = torch.randn(K, D, generator=g)
    C = C / C.norm(dim=1, keepdim=True)                  # unit directions
    real_norms = real_centroids.norm(dim=1)              # (K,)
    perm = torch.randperm(K, generator=g)                # shuffle the norm assignment
    target_norms = real_norms[perm]
    return (C * target_norms.unsqueeze(1)).float()
