"""SL-CBM feature-family core (added 2026-10-04).

SL-CBM's deployed head is Linear(LayerNorm(c)) on its pooled concept scores c. The family
input is h = LayerNorm(c) (`slcbm_h`, extracted in the sl-cbm env by
experiments/cub_slcbm/extract_features.py); the head is linear on h, so a clean-train
standardizer on h is folded into W_g/b_g at export (clean logits unchanged, asserted) and
ReStd / LPR are defined exactly as for every other family (identity concept layer on h).
"""
from __future__ import annotations

from cbm.feature_family import make_loaders
from references.core import (  # noqa: F401
    load_artifacts as _load_artifacts, logits_from_std, raw_acts_from_emb, std_acts_from_emb,
)
from datasets.paths import DATA_DIR

FEATURE_KEY = "slcbm_h"
load_emb_split, load_cell = make_loaders(FEATURE_KEY, DATA_DIR / "slcbm_feats")


def load_artifacts(model_dir, device: str = "cpu") -> dict:
    art = _load_artifacts(model_dir, device=device)
    art["n_concepts"] = int(art["W_g"].shape[1])
    return art
