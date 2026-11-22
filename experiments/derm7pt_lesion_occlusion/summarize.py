#!/usr/bin/env python
"""Tables (summary.md) and the 6 x 6 contact sheet (figures/contact_sheet.png) of the Derm7pt lesion
occlusion (added 2026-11-15). CPU, seconds. Reads results/<fam>.json from run_lesion_occlusion.py.

    python summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_lesion_occlusion import CFG, occlude  # noqa: E402

NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
CN = {"a_full": "(a) full", "b_lesion_black": "(b) lesion black", "c_lesion_skinfill": "(c) lesion skin-fill",
      "d_lesionbox_black": "(d) lesion box black", "e_skin_black": "(e) skin black", "f_skin_lesionfill": "(f) skin lesion-fill"}


def contact_sheet() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gt = torch.load(REPO / CFG["gt"], weights_only=False)
    meta = json.loads((REPO / "data/concept_localization_px/derm7pt/meta.json").read_text())
    y = np.array(meta["y"]["dcbm"])
    ok = gt["ok"].numpy()
    rng = np.random.default_rng(CFG["seed"])
    idx = np.concatenate([np.sort(rng.choice(np.where(ok & (y == 0))[0], 3, replace=False)),
                          np.sort(rng.choice(np.where(ok & (y == 1))[0], 3, replace=False))])
    px = np.load(REPO / CFG["pixels"], mmap_mode="r")
    mk = gt["obj_mask"].numpy()
    fig, axs = plt.subplots(6, 6, figsize=(13, 13.6))
    for j, cond in enumerate(CFG["conditions"]):
        imgs = occlude(np.asarray(px[idx]), mk[idx], cond)
        for i in range(6):
            ax = axs[i, j]
            ax.imshow(imgs[i]); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(CN[cond], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{meta['ids'][idx[i]]}\n{'melanoma' if y[idx[i]] == 0 else 'other'}", fontsize=9)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "contact_sheet.png", dpi=110)
    print("contact sheet:", [meta["ids"][i] for i in idx])


def main() -> None:
    contact_sheet()
    R = {f: json.loads((HERE / "results" / f"{f}.json").read_text()) for f in CFG["families"] if (HERE / "results" / f"{f}.json").exists()}
    C_ = CFG["conditions"]
    hdr = "| model | " + " | ".join(CN[c] for c in C_) + " |"
    sep = "|---|" + "---|" * len(C_)
    L = ["# Derm7pt lesion occlusion, six deployed CBMs (2026-11-15)", "",
         "Test-time occlusion of the deployed models (no retraining), Ch 6 clean frame, 310 test images with a kept SAM2 "
         "pseudo-lesion mask (n_melanoma in the json). "
         "Definitions in config.yaml.", "",
         "## Condition (a) on all 395 test images vs the reference clean AUROC", "",
         "| model | AUROC (a), 395 | ± | reference | abs diff | reference file |", "|---|---|---|---|---|---|"]
    for f, r in R.items():
        c = r["check_a_395"]
        L.append(f"| {NAMES[f]} | {c['auroc']:.4f} | {c['auroc_halfwidth']:.3f} | {c['reference_auroc']:.4f} | {c['abs_diff']:.4f} | {c['reference_file']} |")
    L += ["", "## AUROC melanoma vs rest (retained share of the clean AUROC above chance), clean frame, n = 310", "", hdr, sep]
    for f, r in R.items():
        cells = []
        for c in C_:
            m = r["clean"][c]
            cells.append(f"{m['auroc']:.3f} ± {m['auroc_halfwidth']:.3f}" + ("" if c == "a_full" else f" ({m['retained_share']:.2f})"))
        L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
    L += ["", "## Top-3 explanation Jaccard vs (a) [top-1 change share], clean frame, n = 310", "", hdr, sep]
    for f, r in R.items():
        cells = ["1"] + [f"{r['clean'][c]['expl_jaccard']:.3f} [{r['clean'][c]['top1_change_share']:.2f}]" for c in C_[1:]]
        L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
    L += ["", "## Balanced accuracy at argmax (prediction-change share vs (a)), clean frame, n = 310", "", hdr, sep]
    for f, r in R.items():
        cells = [f"{r['clean'][c]['bacc']:.3f}" + ("" if c == "a_full" else f" ({r['clean'][c]['pred_change_share']:.2f})") for c in C_]
        L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
    if all("s3_mean" in r for r in R.values()):
        L += ["", "## Severity 3, mean over the ten corruptions: AUROC (retained share vs the same corruption's (a)), n = 310", "",
              "Occlusion applied to the corrupted pixels (<corr>_s3.npy). Retained share and Jaccard are per corruption against "
              "that corruption's full image (a), then averaged; the json also holds the retained share against the clean (a).", "", hdr, sep]
        for f, r in R.items():
            cells = [f"{r['s3_mean'][c]['auroc']:.3f}" + ("" if c == "a_full" else f" ({r['s3_mean'][c]['retained_share']:.2f})") for c in C_]
            L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
        L += ["", "## Severity 3, mean over the ten corruptions: top-3 explanation Jaccard vs the same corruption's (a)", "", hdr, sep]
        for f, r in R.items():
            cells = ["1"] + [f"{r['s3_mean'][c]['expl_jaccard']:.3f}" for c in C_[1:]]
            L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
    L += ["", "## Wall time per job (s)", "", "| model | clean | s3 | total | SLURM job |", "|---|---|---|---|---|"]
    for f, r in R.items():
        L.append(f"| {NAMES[f]} | {r['seconds_clean']:.0f} | {r.get('seconds_s3', float('nan')):.0f} | {r['seconds_total']:.0f} | {r['slurm_job_id']} |")
    (HERE / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
