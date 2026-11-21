"""Stratified fit / hold split of the 128k ImageNet val pool, shared by both wrappers."""
from __future__ import annotations

import numpy as np


def split_indices(y_int, hold_frac: float = 0.1, seed: int = 0):
    """(fit_idx, hold_idx): per class, round(hold_frac * n_c) images held out for epoch
    selection / val metrics; rng fixed so every arm and seed sees the same pool."""
    y = np.asarray(y_int).astype(np.int64)
    rng = np.random.default_rng(seed)
    hold = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        n_h = max(1, int(round(hold_frac * len(idx))))
        hold.append(rng.choice(idx, size=n_h, replace=False))
    hold = np.sort(np.concatenate(hold))
    mask = np.ones(len(y), dtype=bool)
    mask[hold] = False
    return np.where(mask)[0], hold
