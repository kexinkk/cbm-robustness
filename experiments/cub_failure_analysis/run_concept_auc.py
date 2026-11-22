"""Concept-prediction AUC under corruption on CUB (RQ1 concept outputs; added 2026-10-04).

Does each family still rank images correctly on each concept when the input is corrupted?
AUC is per concept over the full test set (5,794 images), macro-averaged over the Koh-112
attributes. AUC is invariant to a per-concept monotone shift / rescale, so a family whose
accuracy drops while concept AUC holds has concepts that are still ordered correctly but
shifted, which is the readout misalignment ReStd removes (RQ1 decomposition).

Families with an exact concept <-> attribute correspondence:
    pcbm     PCBM-CAV, raw CAV projection <z, c_k>/||c_k||^2 (Koh-112, deployed model_cav_attr)
    slcbm    SL-CBM pooled concept scores `slcbm_c` (Koh-112, deployed seed; data/slcbm_feats/cub)
    z_probe  reference: 112 independent logistic attribute probes on clean-train CLIP z
             (an attribute readout with no bottleneck; L2 chosen on clean val by macro AUC)
DCBM / CFM have no attribute correspondence (n/a); LF-CBM / SALF-CBM need a text match (not here).

Labels:
    class   Koh class-level label (majority vote on our train split), the label PCBM-CAV and
            SL-CBM were trained with -> primary
    image   CUB image-level label, only entries with certainty >= 3 ("probably"/"definitely")
            -> secondary (noisy, but per image)

Writes experiments/cub_failure_analysis/<family>/concept_auc.json.
    python run_concept_auc.py --families pcbm z_probe
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

from datasets.cub_parts import META, _tables
from cbm.families import Family
from datasets.paths import DATA_DIR
from cbm.pcbm.cub_attributes import class_attribute_labels, kept_attribute_names

HERE = Path(__file__).resolve().parent
CORRS = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog", "random_pixel_dropout",
         "salt_and_pepper", "sparse_random_occlusion", "patch_masking", "row_column_dropout",
         "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]
MIN_CERT = 3
L2_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


# --- labels -------------------------------------------------------------------------

def label_tables():
    """(keep [112], names [112], class_label_of(id) -> [112], image_label [N_img_idx -> (lab, mask)])."""
    keep, classes, cls_lab = class_attribute_labels()
    idx_to_file, file_to_idx, _, _ = _tables()
    cpos = {c: k for k, c in enumerate(classes)}
    col = {int(a): j for j, a in enumerate(keep)}
    img_lab, img_mask = {}, {}
    for line in (META / "CUB_200_2011" / "attributes" / "image_attribute_labels.txt").read_text().splitlines():
        p = line.split()
        i, a, present, cert = int(p[0]), int(p[1]) - 1, int(p[2]), int(p[3])
        if a not in col:
            continue
        lab = img_lab.setdefault(i, np.zeros(len(keep), np.uint8))
        msk = img_mask.setdefault(i, np.zeros(len(keep), bool))
        lab[col[a]] = present
        msk[col[a]] = cert >= MIN_CERT
    def cls_of(name):
        return idx_to_file[file_to_idx[name]].split("/")[0]
    def labels(ids):
        idx = [file_to_idx[i] for i in ids]
        yc = np.stack([cls_lab[cpos[cls_of(i)]] for i in ids])
        yi = np.stack([img_lab[k] for k in idx]); mi = np.stack([img_mask[k] for k in idx])
        return yc, yi, mi
    return keep, kept_attribute_names(keep), labels


def macro_auc(scores: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None):
    """Mean over concepts with both classes present; returns (macro, per-concept list)."""
    per = []
    for k in range(y.shape[1]):
        m = slice(None) if mask is None else mask[:, k]
        yk, sk = y[m, k], scores[m, k]
        per.append(float(roc_auc_score(yk, sk)) if 0 < yk.sum() < len(yk) else float("nan"))
    return float(np.nanmean(per)), per


# --- concept scores per family ------------------------------------------------------

class Scorer:
    """scores(cell) -> (ids, [N,112] concept scores) in the Koh-112 order of `names`."""

    def __init__(self, fam: str, names: list[str], device: str):
        self.fam, self.device = fam, device
        if fam == "pcbm":
            self.F = Family("cub", "pcbm", device=device)
            got = [c for c in self.F.art["concepts"] if c]
            assert got == names, "PCBM-CAV concept order != Koh-112 order"
        elif fam == "slcbm":
            self.root = DATA_DIR / "slcbm_feats" / "cub"
            attrs = json.loads((DATA_DIR / "checkpoints" / "slcbm" / "cub_processed" / "attributes.json")
                               .read_text())["attributes"]
            assert attrs == names, "SL-CBM concept order != Koh-112 order"
        elif fam == "z_probe":
            self.F = Family("cub", "lp", device=device)
        else:
            raise ValueError(fam)

    def fit_probe(self, labels):
        """112 logistic attribute probes on clean-train z (class-level labels), L2 by val AUC."""
        ids, Xtr, _ = self.F.clean("train")
        idv, Xva, _ = self.F.clean("val")
        ytr = torch.tensor(labels(ids)[0], dtype=torch.float32)
        yva = labels(idv)[0]
        self.mu, self.sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
        Xtr = (Xtr - self.mu) / self.sd
        best = None
        sel = {}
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
            name = "clean_test.pt" if cell == "clean" else f"cells/{cell}.pt"
            d = torch.load(self.root / name, map_location="cpu")
            return list(d["image_ids"]), d["slcbm_c"].float().numpy()
        if cell == "clean":
            ids, z, _ = self.F.clean("test")
        else:
            corr, sev = cell.rsplit("_s", 1)
            ids, z = self.F.test_cell(corr, int(sev))
        with torch.no_grad():
            if self.fam == "pcbm":
                s = self.F.concepts(z)
            else:
                s = ((z - self.mu) / self.sd).to(self.device) @ self.W.t() + self.b
        return list(ids), s.cpu().numpy()


def _fit_bce(X, Y, *, l2: float, device: str, max_iter: int = 500):
    X, Y = X.to(device), Y.to(device)
    W = torch.zeros(Y.shape[1], X.shape[1], device=device, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ W.t() + b, Y) + l2 * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["pcbm", "z_probe"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    keep, names, labels = label_tables()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=HERE).stdout.strip()
    deployed = yaml.safe_load((HERE.parent / "cub_slcbm" / "config.yaml").read_text()).get("deployed_seed")
    for fam in args.families:
        sc = Scorer(fam, names, args.device)
        out = {"dataset": "cub", "family": fam, "git_sha": sha, "attributes": names,
               "label_primary": "class (Koh class-level vote, our train split)",
               "label_secondary": f"image (CUB image-level, certainty >= {MIN_CERT})", "cells": {}}
        if fam == "z_probe":
            out["probe"] = sc.fit_probe(labels)
        if fam == "slcbm":
            out["deployed_seed"] = deployed
        for cell in ["clean"] + [f"{c}_s{s}" for c in CORRS for s in SEVS]:
            ids, s = sc.scores(cell)
            yc, yi, mi = labels(ids)
            auc_c, per_c = macro_auc(s, yc)
            auc_i, _ = macro_auc(s, yi, mi)
            out["cells"][cell] = {"n": len(ids), "auc_class": auc_c, "auc_image": auc_i,
                                  "per_concept_class": per_c}
            print(f"{fam:8s} {cell:32s} auc_class {auc_c:.4f}  auc_image {auc_i:.4f}", flush=True)
        od = HERE / fam
        od.mkdir(exist_ok=True)
        (od / "concept_auc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
