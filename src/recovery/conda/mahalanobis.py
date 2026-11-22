"""Class-conditional Mahalanobis stats for CSA.

Ports `sample_estimator` and `compute_mahalanobis` from
`github.com/jihyechoi77/CONDA :: adaptation/utils.py`, which in turn cites
`deeplearning-wisc/knn-ood :: util/mahalanobis_lib.py`. Departures from
upstream:
  - Pure-numpy on the estimator side, torch on the distance side. Caller
    handles device placement; no hardcoded `.cuda()` calls.
  - `sample_estimator` returns numpy float32 stats so they can be cached
    to disk without device assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import sklearn.covariance
import torch


@dataclass
class SourceStats:
    """Class-conditional Gaussian fit on K-dim concept activations.

    `means[c]`      — (K,) class-c sample mean.
    `precisions[c]` — (K, K) inverse of class-c empirical covariance.
    """
    means: List[np.ndarray]
    precisions: List[np.ndarray]

    @property
    def num_classes(self) -> int:
        return len(self.means)

    @property
    def n_features(self) -> int:
        return int(self.means[0].shape[0])

    def to_torch(self, device: str | torch.device) -> Dict[str, List[torch.Tensor]]:
        """Bundle for `mahalanobis_distance`: per-class mean + precision tensors."""
        means = [torch.from_numpy(m).to(device) for m in self.means]
        precisions = [torch.from_numpy(p).to(device) for p in self.precisions]
        return {"mean": means, "precision": precisions}


def sample_estimator(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    estimator: str = "empirical",
) -> SourceStats:
    """Fit class-conditional Gaussian to (features, labels) on the K-dim concept axis.

    `features` — (N, K) numpy float array of concept activations
    `labels`   — (N,) integer class labels in [0, num_classes)
    `estimator`— "empirical" matches upstream CONDA (sklearn EmpiricalCovariance);
                 "ledoit_wolf" shrinks toward identity.

    NOTE: per-class fitting is the wrong tool at K > CLIP-dim. The bank-logit
    covariance is rank-≤512 by construction (the bank is a 512→K linear lift:
    centroids are (K, 512) on CLIP ViT-B/16), so on ImageNet (K=2048) every
    per-class covariance is singular and LedoitWolf *under*-regularizes it
    (precision cond# ~1e11) → CSA degrades accuracy (−3.1pp). This is a
    rank/conditioning failure, not a sample-count one (pooling N→1.15M leaves
    cond# at ~1e11). Use `sample_estimator_pooled(..., shrinkage>0)` instead:
    a pooled, isotropically-shrunk metric is well-conditioned and recovers
    +6.1pp on ImageNet. CIFAR (K=215 < 512) is full-rank, so per-class works.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D (N, K); got shape {features.shape}")
    if labels.shape[0] != features.shape[0]:
        raise ValueError(
            f"features ({features.shape[0]}) and labels ({labels.shape[0]}) "
            f"row-count mismatch"
        )

    if estimator == "empirical":
        est = sklearn.covariance.EmpiricalCovariance(assume_centered=False)
    elif estimator == "ledoit_wolf":
        est = sklearn.covariance.LedoitWolf(assume_centered=False)
    else:
        raise ValueError(f"unknown estimator: {estimator!r}")

    means: List[np.ndarray] = []
    precisions: List[np.ndarray] = []
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            raise ValueError(f"class {c} has 0 samples in source-stats fit")
        feats_c = features[idx]
        mean_c = feats_c.mean(0)
        est.fit(feats_c - mean_c)
        means.append(mean_c.astype(np.float32))
        precisions.append(est.precision_.astype(np.float32))

    return SourceStats(means=means, precisions=precisions)


def sample_estimator_pooled(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    shrinkage: float = 0.0,
) -> tuple["SourceStats", Dict[str, float]]:
    """Tied (pooled) within-class covariance: per-class means, ONE shared precision.

    Mitigation for the rank-deficient bank-logit covariance on imagenet. The
    bank is a 512→K linear lift (centroids (K, 512), CLIP ViT-B/16), so the
    activation covariance is rank-≤512 — singular at K=2048 regardless of N.
    Pooling alone does NOT fix it (cond# stays ~1e11 even at N=1.17M); the
    fix is `shrinkage > 0`, which lifts the ~1536 null-space eigenvalues to a
    floor → well-conditioned LDA tied-covariance metric (s=0.3 → cond# ~3.8e3,
    CSA recovers +6.1pp on imagenet; the result is flat over s∈[0.1, 0.5]).

    `shrinkage` ∈ [0, 1] optionally blends the pooled covariance toward
    isotropic before inversion: Σ ← (1−s)·Σ + s·(tr Σ / K)·I (s=0 = pure MLE).

    Returns `(SourceStats, info)`. `info` carries the precision condition
    number, the shrinkage used, and the pooled sample count. The returned
    `SourceStats.precisions` is a length-`num_classes` list of references to
    ONE shared (K, K) array — no per-class copies, so it slots into
    `mahalanobis_loss` unchanged.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D (N, K); got shape {features.shape}")
    if labels.shape[0] != features.shape[0]:
        raise ValueError(
            f"features ({features.shape[0]}) and labels ({labels.shape[0]}) "
            f"row-count mismatch"
        )
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in [0, 1]; got {shrinkage}")

    K = features.shape[1]
    means: List[np.ndarray] = []
    scatter = np.zeros((K, K), dtype=np.float64)
    n_total = 0
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            raise ValueError(f"class {c} has 0 samples in pooled source-stats fit")
        feats_c = features[idx]
        mean_c = feats_c.mean(0)
        means.append(mean_c.astype(np.float32))
        centered = (feats_c - mean_c).astype(np.float64)
        scatter += centered.T @ centered
        n_total += feats_c.shape[0]

    cov = scatter / float(n_total)  # pooled within-class MLE covariance
    if shrinkage > 0.0:
        mu = float(np.trace(cov) / K)
        cov = (1.0 - shrinkage) * cov + shrinkage * mu * np.eye(K)
    precision = np.linalg.inv(cov).astype(np.float32)

    shared = [precision] * num_classes  # references — not copies
    info = {
        "cond": float(np.linalg.cond(precision)),
        "shrinkage": float(shrinkage),
        "n_total": int(n_total),
    }
    return SourceStats(means=means, precisions=shared), info


def mahalanobis_distance(
    x: torch.Tensor, mean: torch.Tensor, precision: torch.Tensor
) -> torch.Tensor:
    """Batched Mahalanobis distance² for (x - mean) ⋅ precision ⋅ (x - mean)ᵀ.

    `x`         — (B, K)
    `mean`      — (B, K)        per-row class mean
    `precision` — (B, K, K)     per-row class precision matrix
    Returns     — (B,)
    """
    zero_f = x - mean
    term = torch.bmm(
        torch.bmm(zero_f.unsqueeze(1), precision), zero_f.unsqueeze(-1)
    )
    return term.squeeze(-1).squeeze(1)


def _stacked(stats: Dict[str, List[torch.Tensor]]):
    """(C,K) means + (C,K,K) precisions, memoised on the stats dict.

    The per-class lists are stacked once and cached under private keys so the
    all-class distance einsum below does not re-stack (and re-allocate the
    (C,K,K) precision tensor) on every optimizer step.
    """
    M = stats.get("_M")
    if M is None or M.device != stats["mean"][0].device:
        M = torch.stack([m.float() for m in stats["mean"]])          # (C, K)
        P = torch.stack([p.float() for p in stats["precision"]])     # (C, K, K)
        stats["_M"], stats["_P"] = M, P
    return stats["_M"], stats["_P"]


def mahalanobis_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    stats: Dict[str, List[torch.Tensor]],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CONDA CSA loss: increase inter-class separation, decrease intra-class variation.

    Vectorised re-implementation of `adaptation.adaptations.mahalanobis`:
      L = 3 * log(intra) - log(inter)
    where `intra` is Mahalanobis² from the predicted-class Gaussian and
    `inter` is the mean Mahalanobis² across all other class Gaussians. The
    all-class distances are computed with a single einsum instead of a
    Python loop over classes (identical values, ~C× faster).

    `eps` floors both Mahalanobis² terms before the log. With a free K×K proj
    and few samples per class, `intra` can be driven to ~0 (the sample mapped
    onto its class mean), and `3*log(intra)` is unbounded below — the loss then
    rewards overfitting `proj` far from I and the adapted head collapses to
    chance. The floor bounds the objective; it is inactive above `eps`.

    `x`     — (B, K) concept activations
    `y`     — (B,) predicted class indices (pseudo-labels in source-free mode)
    `stats` — {"mean": [(K,) per class], "precision": [(K,K) per class]} on x.device
    Returns — (B,) per-sample loss; caller .mean(0)s.
    """
    M, P = _stacked(stats)                                  # (C,K), (C,K,K)
    num_classes = M.shape[0]
    diff = x.unsqueeze(1) - M.unsqueeze(0)                  # (B, C, K)
    tmp = torch.einsum("bck,ckl->bcl", diff, P)             # (B, C, K)
    d2 = (tmp * diff).sum(-1)                               # (B, C) all-class Mahalanobis²

    rows = torch.arange(x.shape[0], device=x.device)
    intra = d2[rows, y]                                     # (B,)
    inter = (d2.sum(1) - intra) / (num_classes - 1)         # (B,) mean over other classes

    return 3 * torch.log(intra.clamp_min(eps)) - torch.log(inter.clamp_min(eps))
