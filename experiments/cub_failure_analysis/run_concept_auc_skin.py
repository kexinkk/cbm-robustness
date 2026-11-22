"""Concept-prediction AUC under corruption on SkinCon / Derm7pt (RQ1c.3; added 2026-10-13).

Same definition as run_concept_auc.py (CUB): per-concept ROC-AUC over the full test set, macro
mean over concepts with both labels present, clean + the 50 corrupted cells, deployed models.

Families with an exact concept <-> label correspondence (deployed concept sets, author 2026-10-13):
    pcbm     PCBM-CAV, raw CAV projection (SkinCon all 48, Derm7pt PCBM's 8)
    slcbm    SL-CBM pooled concept scores `slcbm_c` (deployed seed; feature tree from the xfamily
             config `feat_ds`, e.g. slcbm_feats/skincon_allconcepts)
    z_probe  reference: one logistic probe per concept on clean-train CLIP z (no bottleneck),
             L2 chosen on clean val by macro AUC
DCBM / CFM / LF-CBM / SALF-CBM have no label correspondence (n/a).

Labels are image-level (both datasets annotate each image):
    auc       primary: the SL-CBM training labels (build_inputs_skin.py pkls; Derm7pt value present = 1,
              absent or another value = 0)
    auc_pcbm  Derm7pt only: PCBM's rule (value 1, absent 0, the opposite value excluded)

Writes experiments/<ds>_failure_analysis/<family>/concept_auc.json.
    python run_concept_auc_skin.py --dataset skincon --families pcbm slcbm z_probe
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_concept_auc import CORRS, L2_GRID, SEVS, _fit_bce, macro_auc  # noqa: E402

from cbm.families import Family, load_xfamily_cfg  # noqa: E402
from datasets.paths import DATA_DIR, EXPERIMENTS_DIR  # noqa: E402
from cbm.pcbm.skin_cav import DERM_CONCEPTS, derm7pt_labels  # noqa: E402


def label_fn(ds: str):
    """(concept names, labels(ids) -> (y [N,K], y_pcbm [N,K] or None, mask_pcbm or None))."""
    entry = load_xfamily_cfg()["families"]["slcbm"][ds]
    stem = entry.get("feat_ds", ds)                    # same tree name as the deployed SL-CBM inputs
    proc = DATA_DIR / "checkpoints" / "slcbm" / f"{stem}_processed"
    names = json.loads((proc / "attributes.json").read_text())["concepts"]
    lab = {}
    for split in ("train", "val", "test"):
        for r in pickle.load(open(proc / f"{split}.pkl", "rb")):
            lab[r["id"]] = r["attribute_label"]
    pcbm = None
    if ds == "derm7pt":
        assert names == DERM_CONCEPTS, "Derm7pt concept order != PCBM's 8"
        sp = EXPERIMENTS_DIR / "derm7pt_baseline" / "splits"
        rows = [r for s in ("train", "val", "test") for r in csv.DictReader(open(sp / f"{s}.tsv"), delimiter="\t")]
        pcbm = {r["image_id"]: [derm7pt_labels(r)[c] for c in names] for r in rows}

    def labels(ids):
        y = np.array([lab[i] for i in ids])
        if pcbm is None:
            return y, None, None
        yp = np.array([pcbm[i] for i in ids])
        return y, (yp == 1).astype(int), yp != -1
    return names, labels


class Scorer:
    """scores(cell) -> (ids, [N,K] concept scores) in the order of `names`."""

    def __init__(self, ds: str, fam: str, names: list[str], device: str):
        self.ds, self.fam, self.device = ds, fam, device
        if fam == "pcbm":
            self.F = Family(ds, "pcbm", device=device)
            assert [c for c in self.F.art["concepts"] if c] == names, "PCBM-CAV concept order != label order"
        elif fam == "slcbm":
            entry = load_xfamily_cfg()["families"]["slcbm"][ds]
            self.root = DATA_DIR / "slcbm_feats" / entry.get("feat_ds", ds)
        elif fam == "z_probe":
            self.F = Family(ds, "lp", device=device)
        else:
            raise ValueError(fam)

    def fit_probe(self, labels):
        ids, Xtr, _ = self.F.clean("train")
        idv, Xva, _ = self.F.clean("val")
        ytr = torch.tensor(labels(ids)[0], dtype=torch.float32)
        yva = labels(idv)[0]
        self.mu, self.sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
        Xtr = (Xtr - self.mu) / self.sd
        best, sel = None, {}
        for l2 in L2_GRID:
            W, b = _fit_bce(Xtr, ytr, l2=l2, device=self.device)
            s = ((Xva - self.mu) / self.sd).to(self.device) @ W.t() + b
            sel[l2] = macro_auc(s.cpu().numpy(), yva)[0]
            if best is None or sel[l2] > sel[best[0]]:
                best = (l2, W, b)
        self.l2, self.W, self.b = best
        return {"l2": self.l2, "val_macro_auc": {str(k): v for k, v in sel.items()}}

    def scores(self, cell: str):
        if self.fam == "slcbm":
            d = torch.load(self.root / ("clean_test.pt" if cell == "clean" else f"cells/{cell}.pt"),
                           map_location="cpu", weights_only=False)
            return list(d["image_ids"]), d["slcbm_c"].float().numpy()
        if cell == "clean":
            ids, z, _ = self.F.clean("test")
        else:
            corr, sev = cell.rsplit("_s", 1)
            ids, z = self.F.test_cell(corr, int(sev))
        with torch.no_grad():
            s = self.F.concepts(z) if self.fam == "pcbm" else \
                ((z - self.mu) / self.sd).to(self.device) @ self.W.t() + self.b
        return list(ids), s.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("skincon", "derm7pt"))
    ap.add_argument("--families", nargs="+", default=["pcbm", "slcbm", "z_probe"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    names, labels = label_fn(a.dataset)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=HERE).stdout.strip()
    xf = load_xfamily_cfg()["families"]
    for fam in a.families:
        sc = Scorer(a.dataset, fam, names, a.device)
        out = {"dataset": a.dataset, "family": fam, "git_sha": sha, "concepts": names,
               "label_primary": "image-level, SL-CBM training labels (build_inputs_skin.py)",
               "deployed": xf.get(fam if fam != "z_probe" else "lp", {}).get(a.dataset), "cells": {}}
        if a.dataset == "derm7pt":
            out["label_secondary"] = "PCBM rule: value 1, absent 0, opposite value excluded"
        if fam == "z_probe":
            out["probe"] = sc.fit_probe(labels)
        for cell in ["clean"] + [f"{c}_s{s}" for c in CORRS for s in SEVS]:
            ids, s = sc.scores(cell)
            y, yp, mp = labels(ids)
            auc, per = macro_auc(s, y)
            rec = {"n": len(ids), "auc": auc, "per_concept": per,
                   "n_scored": int(np.sum(~np.isnan(per)))}
            if yp is not None:
                rec["auc_pcbm"] = macro_auc(s, yp, mp)[0]
            out["cells"][cell] = rec
            print(f"{a.dataset} {fam:8s} {cell:32s} auc {auc:.4f}" +
                  (f"  auc_pcbm {rec['auc_pcbm']:.4f}" if yp is not None else ""), flush=True)
        od = EXPERIMENTS_DIR / f"{a.dataset}_failure_analysis" / fam
        od.mkdir(parents=True, exist_ok=True)
        (od / "concept_auc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
