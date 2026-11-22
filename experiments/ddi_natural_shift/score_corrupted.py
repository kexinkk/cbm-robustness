#!/usr/bin/env python
"""Corrupted DDI (natural shift + corruption) for the SkinCon models (2026-10-25, follow-up to R3-4).

Per model and cell (10 corruptions x 5 severities of the DDI images, corrupt_px.py): stock, ReStd (statistics
from the corrupted DDI cell) and the adapters fitted on SkinCon train with simulated corruptions (CR, LPR,
CR+LPR, ReStd+refit; nothing fitted on DDI). Next to it the same model's SkinCon cell from the RQ3 file, so the
question is whether an adapter recovers the corruption loss on a dataset it was not fitted on.
AUROC (logit difference, positive = malignant) + balanced accuracy; per Fitzpatrick group for AUROC.
Output: <out>/scores_corrupted.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from exp_common import CELLS, CFG, FEATS, OUT, REPO
from score import FEATURE, metrics
from score_adapters import METHODS, margins

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "post_hoc_adaptation_xfamily"))
import run_recovery_xfamily as X  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402

XF = REPO / "experiments" / "post_hoc_adaptation_xfamily"
RQ3_KEY = dict(zip(METHODS, ("b0", "restd", "cr", "lpr", "cr_lpr", "restd_refit")))


def main():
    import yaml
    xf = yaml.safe_load((XF / "config.yaml").read_text())
    corrs = resolve_corruptions(xf["corruption_set"])
    cells = [f"{c}_s{s}" for c in corrs for s in range(1, 6)]
    out = {"dataset": "ddi_corrupted", "cells": cells, "models": {}, "git_sha": X._git_sha()}
    for fam in CFG["families"]:
        fc = xf["families"][fam]
        core = X.load_core(fc["module"])
        md = X._model_dir(fc, "skincon", fc["skincon"].get("model", ""))
        art = core.load_artifacts(md, device="cpu")
        ad = torch.load(XF / "recovery" / "skincon" / "adapters" / f"{fam}.pt", weights_only=False)
        f, key = FEATURE[fam]
        clean = torch.load(FEATS / f"{f}.pt", weights_only=False)
        pos = np.array([c == "malignant" for c in clean["classes"]])
        tone = np.array(clean["skin_tone"])
        mc = margins(core, art, ad, clean[key].float())
        per_cell = {}
        for cell in cells:
            d = torch.load(CELLS / f"{f}_{cell}.pt", weights_only=False)
            assert d["image_ids"] == clean["image_ids"], cell
            ms = margins(core, art, ad, d[key].float())
            per_cell[cell] = {m: metrics(pos, v) for m, v in ms.items()}
            per_cell[cell]["per_tone_auc"] = {t: {m: metrics(pos[tone == t], v[tone == t])["auc"] for m, v in ms.items()}
                                              for t in sorted(set(tone))}
        sk = json.loads((XF / "recovery" / "skincon" / f"{fam}.json").read_text())
        mean = lambda k, m: float(np.mean([per_cell[c][m][k] for c in cells]))
        r = {"model_dir": str(md.relative_to(REPO)),
             "ddi_clean": {m: metrics(pos, v) for m, v in mc.items()},
             "ddi_corrupted_mean": {m: {k: mean(k, m) for k in ("auc", "bal_acc")} for m in METHODS},
             "ddi_corrupted_per_tone_auc": {t: {m: float(np.mean([per_cell[c]["per_tone_auc"][t][m] for c in cells]))
                                                for m in METHODS} for t in sorted(set(tone))},
             "skincon_clean_auc": {m: sk["clean_auc"][RQ3_KEY[m]] for m in METHODS},
             "skincon_corrupted_mean_auc": {m: float(np.mean([sk["per_cell_auc"][RQ3_KEY[m]][c] for c in cells]))
                                            for m in METHODS},
             "per_cell": per_cell}
        out["models"][fam] = r
        dc, dm, sm = r["ddi_clean"]["stock"]["auc"], r["ddi_corrupted_mean"], r["skincon_corrupted_mean_auc"]
        print(f"{fam:9s} DDI clean {dc:.3f} -> corrupted stock {dm['stock']['auc']:.3f} | " +
              "  ".join(f"{m} {dm[m]['auc'] - dm['stock']['auc']:+.3f}" for m in METHODS[1:]) +
              f" || SkinCon stock {sm['stock']:.3f} | " +
              "  ".join(f"{m} {sm[m] - sm['stock']:+.3f}" for m in METHODS[1:]), flush=True)
    (OUT / "scores_corrupted.json").write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT / 'scores_corrupted.json'}")


if __name__ == "__main__":
    main()
