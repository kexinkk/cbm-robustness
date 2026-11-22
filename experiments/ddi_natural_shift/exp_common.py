"""Shared paths for the DDI natural-shift cell (2026-10-24). Imported by every env's extractor."""
from __future__ import annotations

import csv
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
OUT = REPO / CFG["out"]
PX, FEATS = OUT / "px", OUT / "feats"
CELLS = FEATS / "cells"   # corrupted DDI cells (2026-10-25): <feature>_<corr>_s<sev>.pt


def cell_files(px_dir):
    """--cells mode (2026-10-25): corrupted DDI pixels <px_dir>/ddi_<corr>_s<sev>.npy -> [(stem, path)]."""
    return sorted((p.stem[len("ddi_"):], p) for p in Path(px_dir).glob("ddi_*_s*.npy"))


def ddi_rows() -> list[dict]:
    """Metadata rows in DDI_ID order; class names follow SkinCon (class 0 = malignant)."""
    rows = list(csv.DictReader(open(REPO / CFG["metadata"])))
    for r in rows:
        r["class"] = "malignant" if r["malignant"] == "True" else "non_malignant"
    return sorted(rows, key=lambda r: int(r["DDI_ID"]))
