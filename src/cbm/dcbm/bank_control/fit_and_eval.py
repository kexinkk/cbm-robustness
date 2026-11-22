"""Fit + eval a control bank under the S3-V1 head-fit recipe.

Pipeline per bank (mirrors `pipeline.propagate`):

    emb (N, D)
      │  @ Cᵀ / ‖C‖²_per-centroid     (bank logits; skipped for 'raw')
      │  softmax                        (skipped for 'raw')
    feats (N, K)  [or raw emb (N, D) for 'raw']
      │  StandardScaler                 (fit on train, applied to test)
      │  LogisticRegression head        (fit on train)
    logits (N, C)

`bank=None` is the 'raw' condition: features = the CLIP embedding itself, so the
control is a plain linear probe on CLIP (the upper bound — is the bank even
helping?). The scaler + head recipe is identical across all banks so the
comparison isolates bank *content*.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from cbm.dcbm.persistence import LinearProbe
from recovery.retrain.pooled import (
    retrain_logistic_regression,
    retrain_short_sgd,
)


def bank_activations(emb: torch.Tensor, bank: torch.Tensor | None) -> torch.Tensor:
    """Stage-2 features for a bank. `bank=None` → raw CLIP embedding (no bank).

    Matches `pipeline.propagate`: per-centroid norm normalisation then softmax.
    """
    emb = emb.float()
    if bank is None:
        return emb
    bank = bank.float()
    norms_sq_t = (bank ** 2).sum(dim=1, keepdim=True).t()   # (1, K)
    raw = (emb @ bank.t()) / norms_sq_t                     # (N, K)
    return F.softmax(raw, dim=1)


def fit_bank_head(
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    bank: torch.Tensor | None,
    *,
    num_classes: int,
    method: str = "logreg",
    l2_reg: float = 1.0e-4,
    max_iter: int = 1000,
    sgd_epochs: int = 10,
    sgd_lr: float = 1.0e-4,
    sgd_batch_size: int = 512,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[StandardScaler, LinearProbe]:
    """Fit StandardScaler + linear head on clean train features.

    `method`: 'logreg' (sklearn lbfgs — fine for cifar's 10-way) or 'short_sgd'
    (GPU Adam, matches S3-V1's imagenet recipe — 1000-way lbfgs is intractable).
    Returns (scaler, head).
    """
    feats = bank_activations(train_emb, bank).numpy()
    scaler = StandardScaler().fit(feats)
    X = scaler.transform(feats)
    if method == "logreg":
        head = retrain_logistic_regression(
            X, train_labels.numpy(),
            num_classes=num_classes, l2_reg=l2_reg, max_iter=max_iter, seed=seed,
        )
    elif method == "short_sgd":
        head = retrain_short_sgd(
            torch.from_numpy(X).float(), train_labels.long(),
            num_classes=num_classes, epochs=sgd_epochs, lr=sgd_lr,
            batch_size=sgd_batch_size, l2_reg=l2_reg, seed=seed, device=device,
        )
    else:
        raise ValueError(f"unknown method {method!r}; expected logreg|short_sgd")
    return scaler, head


@torch.no_grad()
def _logits(emb, bank, scaler, head):
    feats = bank_activations(emb, bank).numpy()
    X = torch.from_numpy(scaler.transform(feats)).float()
    return head(X)


def eval_bank_over_cells(
    *,
    bank: torch.Tensor | None,
    scaler: StandardScaler,
    head: LinearProbe,
    clean_emb: torch.Tensor,
    labels: torch.Tensor,
    cell_embs: dict[tuple[str, int], torch.Tensor],
) -> dict:
    """Eval a fitted (scaler, head) on clean + every corrupted cell.

    `cell_embs` maps (corruption, severity) -> (N, D) CLIP embeddings (the
    cached test_clip_emb cells). Labels are shared across cells (same subset).

    Returns {'clean_acc', 'mean_corr', 'cells': [{corruption, severity, accuracy}]}.
    """
    labels = labels.long()

    def acc(emb):
        return float((_logits(emb, bank, scaler, head).argmax(-1) == labels).float().mean())

    clean_acc = acc(clean_emb)
    cells = []
    for (corr, sev), emb in sorted(cell_embs.items()):
        cells.append({"corruption": corr, "severity": int(sev), "accuracy": acc(emb)})
    mean_corr = float(np.mean([c["accuracy"] for c in cells])) if cells else float("nan")
    return {"clean_acc": clean_acc, "mean_corr": mean_corr, "cells": cells}
