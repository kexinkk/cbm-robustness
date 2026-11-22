"""Resolve a family's deployed model + its corrupted-cell features.

Single source of truth for "which model is deployed" = `families.yaml` next to
this module: the retrain, head-protocol, zero-out and LOCO runners all read the
same heads through it.

Feature sources (OpenAI-z families dcbm / lfcbm / pcbm / lp / zs read the same CLIP ViT-B/16 embedding z;
feature families with `core.load_cell` (cfm, laion_*, salfcbm, slcbm) read their own per-image features):
    clean test/train z   core.load_emb_split(ds, split)
    corrupted test z     cfg.eval.full_source[ds]            (full test split)
    corrupted train z    cfg.cache.train_cell_root           (disjoint-pool d_k, LOCO)
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import torch
import yaml

from datasets.paths import EXPERIMENTS_DIR

REPO_ROOT = EXPERIMENTS_DIR.parent
# Short `module:` names used in families.yaml / the recovery configs -> family-core module.
CORE_MODULES = {
    "dcbm": "cbm.dcbm.core", "lfcbm": "cbm.lfcbm.core", "pcbm": "cbm.pcbm.core",
    "lp": "references.core", "cfm_fam": "cbm.cfm.family", "laion_fam": "cbm.cfm.laion_family",
    "salfcbm_fam": "cbm.salfcbm.family", "slcbm_fam": "cbm.slcbm.family",
}


def import_core(module: str):
    """Import a family-core module by its registry name (or by its full dotted path)."""
    return importlib.import_module(CORE_MODULES.get(module, module))


FAMILIES_CFG = Path(__file__).resolve().parent / "families.yaml"


def load_families_cfg() -> dict:
    cfg = yaml.safe_load(FAMILIES_CFG.read_text())
    root = os.environ.get("CBM_TRAIN_CELL_ROOT")
    if root:                                   # override the corrupted-train cell root
        cfg["cache"]["train_cell_root"] = str(Path(root) / "{ds}")
    return cfg


load_xfamily_cfg = load_families_cfg           # name used by the older runners


class Family:
    """Deployed family on one dataset: forward + feature IO."""

    def __init__(self, ds: str, fam: str, device: str = "cpu", cfg: dict | None = None,
                 bank: str | None = None):
        self.cfg = cfg or load_families_cfg()
        self.ds, self.fam, self.device = ds, fam, device
        fc = self.cfg["families"][fam]
        self.core = import_core(fc['module'])
        fd = fc[ds]
        self.feat_ds = fd.get("feat_ds", ds)
        self.topk = fd.get("topk")            # per-model explanation top-k override (None = caller default)
        mdir = REPO_ROOT / fd.get("root", "experiments") / fd["exp"]
        model = bank or fd.get("model")       # `bank` overrides the config's deployed model dir
        if model:
            mdir = mdir / model
        self.model_dir = mdir
        self.art = self.core.load_artifacts(mdir, device=device)

    # --- forward -------------------------------------------------------------
    def concepts(self, z: torch.Tensor) -> torch.Tensor:
        """Concept activations the scaler consumes (raw_acts_from_emb)."""
        return self.core.raw_acts_from_emb(z.to(self.device).float(), self.art)

    def logits(self, z: torch.Tensor) -> torch.Tensor:
        a = self.core.std_acts_from_emb(z.to(self.device).float(), self.art)
        return self.core.logits_from_std(a, self.art)

    def logits_restd(self, z: torch.Tensor) -> torch.Tensor:
        """Source-free re-standardization: (mu, sigma) re-estimated on this batch."""
        raw = self.concepts(z)
        a = (raw - raw.mean(0, keepdim=True)) / (raw.std(0, keepdim=True) + 1e-6)
        return self.core.logits_from_std(a, self.art)

    # --- features ------------------------------------------------------------
    def clean(self, split: str):
        """(ids, z, y) in the family's sorted-class label convention."""
        ids, X, y, _ = self.core.load_emb_split(self.feat_ds, split)
        return list(ids), X.float(), y

    def test_cell(self, corr: str, sev: int):
        if hasattr(self.core, "load_cell"):    # feature families (CFM, LAION, SALF-CBM, SL-CBM) read their own cells
            return self.core.load_cell(self.feat_ds, "test", corr, sev)
        p = REPO_ROOT / self.cfg["eval"]["full_source"][self.ds].format(corr=corr, sev=sev)
        d = torch.load(p, map_location="cpu")
        return list(d.get("image_ids", d.get("ids"))), d["clip_emb"].float()

    def train_cell(self, corr: str, sev: int):
        """Corrupted-train z over the fit subset (ids == subset.pt order).
        Returns (ids, z, source)."""
        if hasattr(self.core, "load_cell"):
            ids, x = self.core.load_cell(self.feat_ds, "train", corr, sev)
            return ids, x, "family_load_cell"
        root = Path(self.cfg["cache"]["train_cell_root"].format(ds=self.ds))
        if not root.is_absolute():
            root = REPO_ROOT / root
        d = torch.load(root / f"{corr}_sev{sev}.pt", map_location="cpu")
        return list(d.get("ids", d.get("image_ids"))), d["clip_emb"].float(), "train_cells"

    def fit_subset(self):
        """(ids, y) of the corrupted-train fit pool (train minus val)."""
        root = Path(self.cfg["cache"]["train_cell_root"].format(ds=self.ds))
        if not root.is_absolute():
            root = REPO_ROOT / root
        s = torch.load(root / "subset.pt", map_location="cpu")
        return list(s["ids"]), s["y"]
