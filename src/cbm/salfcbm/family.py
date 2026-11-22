"""SALF-CBM feature-family core (added 2026-10-07).

Input = `salf_c`, SALF-CBM's softmax-pooled 7x7 concept maps (CLIP ViT-B/16 patch + CLS tokens,
1x1 concept layer W_c), extracted by experiments/cub_salfcbm/extract_cells.py. The deployed
model dir already holds the train standardizer (proj_mean/proj_std) and the sparse GLM-SAGA head
(W_g/b_g), i.e. the lp schema: identity concept layer on salf_c, scaler, linear head.
"""
from __future__ import annotations

from cbm.feature_family import make_loaders
from references.core import (  # noqa: F401
    load_artifacts as _load_artifacts, logits_from_std, raw_acts_from_emb, std_acts_from_emb,
)
from datasets.paths import DATA_DIR

FEATURE_KEY = "salf_c"
load_emb_split, load_cell = make_loaders(FEATURE_KEY, DATA_DIR / "salfcbm_feats")


def load_artifacts(model_dir, device: str = "cpu") -> dict:
    art = _load_artifacts(model_dir, device=device)
    for k in ("proj_mean", "proj_std"):
        art[k] = art[k].reshape(-1)
    art["n_concepts"] = int(art["W_g"].shape[1])
    return art
