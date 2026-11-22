"""Figure helpers for RQ3 (added 2026-10-20).

Pairs share their concept vocabulary: A = LF-CBM vs SALF-CBM (LF-CBM's list is a subset of SALF-CBM's),
B = PCBM vs SL-CBM (same attribute list; CUB and skin sets). Example images are drawn with a fixed seed
from images both pair members predict correctly on clean, never hand-picked.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import exp_common as C

PAIRS = {"A": ("lfcbm", "salfcbm"), "B": ("pcbm", "slcbm")}


@lru_cache(None)
def load(ds: str, fam: str, cond: str) -> dict:
    return torch.load(C.HERE / ds / fam / "maps" / f"{cond}.pt", map_location="cpu")


@lru_cache(None)
def gt(ds: str) -> dict | None:
    p = C.HERE / ds / "gt.pt"
    return torch.load(p) if p.exists() else None


def families(ds: str) -> list[str]:
    return C.CFG["datasets"][ds]["families"]


def pairs(ds: str) -> list[str]:
    return [p for p, (fa, fb) in PAIRS.items() if fa in families(ds) and fb in families(ds)]


@lru_cache(None)
def concept_names(ds: str, fam: str) -> list[str]:
    md = Path(C.meta(ds)["model_dir"][fam])
    if fam == "salfcbm":
        return [c for c in (md / "concepts.txt").read_text().split("\n") if c.strip()]
    if fam == "dcbm":   # unnamed centroids: open-vocab names from prep_dcbm_concepts.py
        f = md / "concept_names_vocab.json"
        if f.exists():
            return json.loads(f.read_text())["names"]
    if fam in ("dcbm", "lfcbm", "pcbm"):
        from cbm.families import Family
        return [str(c) for c in Family(ds, fam).art["concepts"]]
    if fam == "slcbm":
        from datasets.paths import DATA_DIR
        sfx = {"cub": "cub", "skincon": "skincon_allconcepts", "derm7pt": "derm7pt"}[ds]
        a = json.loads((DATA_DIR / "checkpoints" / "slcbm" / f"{sfx}_processed" / "attributes.json").read_text())
        return list(a.get("concepts") or a["attributes"])
    if fam == "cfm":
        from cbm.cfm.plan import load_cfg
        ck = Path(load_cfg(C.REPO / "experiments" / "cfm_features" / "config.yaml")["cfm"]["ckpt_dir"])
        return (ck / "SAE" / "concept_names.txt").read_text().split("\n")
    raise ValueError(fam)


def centroid_crop(ds: str, k: int) -> np.ndarray | None:
    """DCBM: nearest SAM2 training crop to centroid k (prep_dcbm_concepts.py), None if not cached.
    Upstream writes crops with cv2.imwrite after BGR->RGB (DCBM segment.py:57), so the files are R/B
    swapped; flipped back here for display (the bank's CLIP embeddings saw the swapped crops)."""
    from PIL import Image
    p = Path(C.meta(ds)["model_dir"]["dcbm"]) / "centroid_crops" / f"c{k}.jpg"
    return np.asarray(Image.open(p).convert("RGB"))[..., ::-1] if p.exists() else None


def name(ds: str, fam: str, k: int, n: int = 26) -> str:
    s = str(concept_names(ds, fam)[k])
    return s if len(s) <= n else s[: n - 1] + "…"


def correct_images(ds: str, fams, n: int, seed: int = 0) -> list[int]:
    """Fixed-seed draw of images every family in `fams` predicts correctly on clean."""
    ok = np.ones(len(C.meta(ds)["ids"]), bool)
    for f in fams:
        d = load(ds, f, "clean")
        ok &= (d["pred"] == d["y"]).numpy()
    if ds in ("cub", "imagenet"):
        ok &= gt(ds)["obj_mask"].flatten(1).any(1).numpy()
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(ok)
    return sorted(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist())
