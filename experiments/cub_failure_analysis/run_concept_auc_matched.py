"""Concept AUROC under corruption for every family via best-matching concepts (RQ1b; added 2026-10-18).

Extends run_concept_auc.py (CUB) / run_concept_auc_skin.py (SkinCon, Derm7pt) beyond the two
families whose concepts are the labelled attributes. Per attribute j, the matched concept is
argmax_k AUC(concept k, label j) on the clean training split (primary labels), frozen, then
scored on clean test + the 50 corrupted cells with the same labels and macro mean as the exact
runners (src/decomposition/concept_matching.py). Concept scores = the
family's raw concept activations (AUC is invariant to the head's per-concept standardization).

Selection on clean data inflates the clean level: compare families by above-chance retention
(AUC - 0.5) / (AUC_clean - 0.5). PCBM-CAV / SL-CBM are run too; `exact_match_rate` = share of
attributes matched to their own concept (sanity check, and the matched-vs-exact gap).

Writes experiments/<ds>_failure_analysis/<family>/concept_auc_matched.json.
    python run_concept_auc_matched.py --dataset cub --families dcbm lfcbm pcbm cfm slcbm salfcbm
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_concept_auc import CORRS, SEVS, label_tables, macro_auc  # noqa: E402
from run_concept_auc_skin import label_fn  # noqa: E402

from decomposition.concept_matching import match_concepts  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import EXPERIMENTS_DIR  # noqa: E402

EXACT = {"pcbm", "slcbm"}   # concepts = the labelled attributes, in label order


def labels_for(ds: str):
    """(attribute names, labels(ids) -> {key: (y, mask or None)}, primary key)."""
    if ds == "cub":
        _, names, lab = label_tables()
        def labels(ids):
            yc, yi, mi = lab(ids)
            return {"auc_class": (yc, None), "auc_image": (yi, mi)}
        return names, labels, "auc_class"
    names, lab = label_fn(ds)
    def labels(ids):
        y, yp, mp = lab(ids)
        return {"auc": (y, None), **({"auc_pcbm": (yp, mp)} if yp is not None else {})}
    return names, labels, "auc"


def scores(F: Family, cell: str, bs: int = 4096):
    if cell in ("train", "clean"):
        ids, z, _ = F.clean("train" if cell == "train" else "test")
    else:
        corr, sev = cell.rsplit("_s", 1)
        ids, z = F.test_cell(corr, int(sev))
    with torch.no_grad():
        s = torch.cat([F.concepts(z[b:b + bs]).float().cpu() for b in range(0, len(z), bs)])
    return list(ids), s.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cub", "skincon", "derm7pt"))
    ap.add_argument("--families", nargs="+", default=["dcbm", "lfcbm", "pcbm", "cfm", "slcbm", "salfcbm"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    names, labels, primary = labels_for(a.dataset)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=HERE).stdout.strip()
    for fam in a.families:
        od = EXPERIMENTS_DIR / f"{a.dataset}_failure_analysis" / fam
        target = od / "concept_auc_matched.json"
        if target.exists() and not a.force:
            print(f"[skip] {target} exists"); continue
        F = Family(a.dataset, fam)
        ids, s = scores(F, "train")
        idx, sel = match_concepts(s, labels(ids)[primary][0])
        ok = idx >= 0
        cnames = F.art.get("concepts")
        out = {"dataset": a.dataset, "family": fam, "model_dir": str(F.model_dir), "git_sha": sha,
               "K": int(s.shape[1]), "attributes": names, "selection": "clean train, primary labels, argmax AUC",
               "matched_concept": idx.tolist(),
               "matched_name": [cnames[k] if cnames is not None and k >= 0 else None for k in idx],
               "selection_auc": sel.tolist(), "selection_macro_auc": float(np.nanmean(sel)),
               "n_matched": int(ok.sum()), "n_distinct_concepts": int(len(set(idx[ok].tolist()))), "cells": {}}
        if fam in EXACT:
            out["exact_match_rate"] = float((idx[ok] == np.arange(len(idx))[ok]).mean())
        for cell in ["clean"] + [f"{c}_s{sv}" for c in CORRS for sv in SEVS]:
            cids, sc = scores(F, cell)
            m = sc[:, np.where(ok, idx, 0)]
            m[:, ~ok] = 0.0                               # unmatched attributes -> constant -> NaN AUC
            rec = {"n": len(cids)}
            for key, (y, mask) in labels(cids).items():
                y = y.copy()
                y[:, ~ok] = 0                             # excluded from the macro mean
                rec[key], per = macro_auc(m, y, mask)
                if key == primary:
                    rec["per_concept"], rec["n_scored"] = per, int(np.sum(~np.isnan(per)))
            out["cells"][cell] = rec
            print(f"{a.dataset} {fam:8s} {cell:32s} " + "  ".join(f"{k} {rec[k]:.4f}" for k in rec
                                                                   if k.startswith("auc")), flush=True)
        od.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, indent=1))
        print(f"[done] {target}  selection {out['selection_macro_auc']:.4f}  distinct {out['n_distinct_concepts']}"
              + (f"  exact {out['exact_match_rate']:.2%}" if fam in EXACT else ""))


if __name__ == "__main__":
    main()
