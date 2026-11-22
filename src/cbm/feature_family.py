"""Families whose head reads a precomputed per-image feature instead of OpenAI z.

Used for CFM (`cfm_max`, 8192-d dense-max SAE concepts) and the LAION-CLIP ZS/LP
rows (`laion_z`, 512-d), both from data/cfm_features/<ds>/ (override with
DCBM_CFM_FEATURES). A feature core is the lp core (identity layer + clean-train
scaler + logistic head) with loaders pointed at those files; it also exposes
`load_cell` so the xfamily harness reads corrupted features instead of z.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

from datasets.paths import DATA_DIR

FEAT_ROOT = Path(os.environ.get("DCBM_CFM_FEATURES", DATA_DIR / "cfm_features"))


@lru_cache(maxsize=8)
def _load(path: str, key: str):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return list(d["image_ids"]), d[key].float(), list(d["classes"])


@lru_cache(maxsize=None)
def class_list(dataset: str, root: Path = FEAT_ROOT) -> list[str]:
    """Sorted unique class strings of the clean train split = label index order
    (same convention as lfcbm.load_emb_split)."""
    d = torch.load(root / dataset / "clean_train.pt", map_location="cpu", weights_only=False)
    return sorted(set(d["classes"]))


def make_loaders(key: str, root: Path = FEAT_ROOT):
    """`root` (added 2026-10-03): feature tree other than cfm_features (e.g. LCBM's
    mean-pooled CLIP patch tokens), same <ds>/{clean_<split>,cells/*,train_cells/*}.pt layout."""
    FEAT_ROOT = Path(root)  # noqa: N806  (shadows the module default inside the loaders)
    def load_emb_split(dataset: str, split: str, cache: bool = True):
        """(ids, X [N,D], y, classes). ImageNet train = the 100/class feature subset
        plus, if present, train_cells/clean_subset.pt (the xfamily fit ids)."""
        ids, X, cls = _load(str(FEAT_ROOT / dataset / f"clean_{split}.pt"), key)
        extra = FEAT_ROOT / dataset / "train_cells" / "clean_subset.pt"
        if split == "train" and extra.exists():
            ids2, X2, cls2 = _load(str(extra), key)
            seen = set(ids)
            keep = [k for k, i in enumerate(ids2) if i not in seen]
            ids = ids + [ids2[k] for k in keep]
            X = torch.cat([X, X2[keep]])
            cls = cls + [cls2[k] for k in keep]
        classes = class_list(dataset, FEAT_ROOT)
        idx = {c: k for k, c in enumerate(classes)}
        y = torch.tensor([idx[c] for c in cls], dtype=torch.long)
        return ids, X, y, classes

    def load_cell(dataset: str, kind: str, corruption: str, severity: int):
        """kind='test' → cells/<c>_s<s>.pt; kind='train' → train_cells/<c>_sev<s>.pt."""
        f = (FEAT_ROOT / dataset / "cells" / f"{corruption}_s{severity}.pt" if kind == "test"
             else FEAT_ROOT / dataset / "train_cells" / f"{corruption}_sev{severity}.pt")
        ids, X, _ = _load(str(f), key)
        return ids, X

    return load_emb_split, load_cell
