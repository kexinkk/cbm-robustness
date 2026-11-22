#!/usr/bin/env python
"""Tables of the Derm7pt mask re-audit Part 3 (added 2026-11-15)
-> summary.md. CPU, seconds. Reads results/<fam>.json (run_masked_occlusion.py) and proxy.json (build_mask_variants.py).

    python summarize_reaudit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
CN = {"b_lesion_black": "(b) lesion black", "d_lesionbox_black": "(d) lesion box black", "e_skin_black": "(e) skin black"}
VN = {"sam2": "SAM2 mask (lesion-occlusion mask, copied)", "dil12": "dil12 (SAM2 dilated 12 px, 25 x 25 square)",
      "dil24": "dil24 (SAM2 dilated 24 px, 49 x 49 square)", "union": "union (SAM2 OR Otsu estimate)"}


def main() -> None:
    R = {f: json.loads((HERE / "results" / f"{f}.json").read_text()) for f in CFG["families"] if (HERE / "results" / f"{f}.json").exists()}
    P = json.loads((HERE / "proxy.json").read_text())
    C_ = CFG["conditions"]
    hdr, sep = "| model | (a) full | " + " | ".join(CN[c] for c in C_) + " |", "|---|---|" + "---|" * len(C_)
    L = ["# Derm7pt mask re-audit, Part 3: occlusion with repaired masks (2026-11-15)", "",
         "Test-time occlusion of the six deployed models, clean frame, the 310 images with a kept SAM2 mask (69 melanoma). "
         "Conditions as derm7pt_lesion_occlusion (b inside mask -> 0, d mask bounding box -> 0, e outside mask -> 0). Cells: AUROC melanoma vs rest "
         "± bootstrap 95 % half-width (1000 resamples, seed 0, the spec-26 resample indices) (retained share "
         "(AUROC_x - 0.5) / (AUROC_a - 0.5), AUROC_a = lesion-occlusion condition (a) on the same 310 images). Definitions: config.yaml.", "",
         "## Check: condition (a) on the 310 images recomputed vs derm7pt_lesion_occlusion", "",
         "| model | AUROC (a) lesion occl. | AUROC (a) now | abs diff | ± lesion occl. | ± now | max abs logit diff | top-3 identical share | gate 395 diff |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f, r in R.items():
        c = r["check_a_spec26"]
        L.append(f"| {NAMES[f]} | {c['auroc_spec26']:.4f} | {c['auroc_now']:.4f} | {c['abs_diff_auroc']:.4f} | {c['halfwidth_spec26']:.3f} | "
                 f"{c['halfwidth_now']:.3f} | {c['max_abs_logit_diff']:.2e} | {c['top3_identical_share']:.3f} | {r['check_a_395']['abs_diff']:.4f} |")
    L += ["", "## Mean fraction of the frame hidden, 310 kept images", "",
          "| mask | mask fraction (hidden in b) | bounding-box fraction (hidden in d) | outside-mask fraction (hidden in e) |", "|---|---|---|---|"]
    for v in ["sam2", "dil12", "dil24", "union"]:
        mf, bf = P["mask_fraction_mean"][v], P["bbox_fraction_mean"][v]
        L.append(f"| {v} | {mf:.3f} | {bf:.3f} | {1 - mf:.3f} |")
    for v in ["sam2"] + list(CFG["mask_variants"]):
        L += ["", f"## AUROC (retained share), {VN[v]}", "", hdr, sep]
        for f, r in R.items():
            src = r["spec26_sam2"] if v == "sam2" else r["mask_variants"][v]["clean"]
            a26 = r["check_a_spec26"]["auroc_spec26"]
            cells = [f"{a26:.3f} ± {r['check_a_spec26']['halfwidth_spec26']:.3f}"]
            for c in C_:
                m = src[c]
                ret = m["retained_share"] if v == "sam2" else m["retained_share_vs_spec26_a"]
                cells.append(f"{m['auroc']:.3f} ± {m['auroc_halfwidth']:.3f} ({ret:.2f})")
            L.append(f"| {NAMES[f]} | " + " | ".join(cells) + " |")
        if v != "sam2":
            f0 = next(iter(R.values()))["mask_variants"][v]
            L.append(f"| mask fraction | | {f0['mask_fraction_mean']:.3f} (SAM2 {f0['sam2_mask_fraction_mean']:.3f}) | "
                     f"bbox {f0['bbox_fraction_mean']:.3f} | outside {1 - f0['mask_fraction_mean']:.3f} |")
    L += ["", "## Top-3 explanation Jaccard vs (a) [top-1 change share], 310 kept images", "",
          "| model | mask | " + " | ".join(CN[c] for c in C_) + " |", "|---|---|" + "---|" * len(C_)]
    for f, r in R.items():
        for v in ["sam2"] + list(CFG["mask_variants"]):
            src = r["spec26_sam2"] if v == "sam2" else r["mask_variants"][v]["clean"]
            L.append(f"| {NAMES[f]} | {v} | " + " | ".join(f"{src[c]['expl_jaccard']:.3f} [{src[c]['top1_change_share']:.2f}]" for c in C_) + " |")
    L += ["", "## Wall time per job (s)", "", "| model | total | SLURM job |", "|---|---|---|"]
    for f, r in R.items():
        L.append(f"| {NAMES[f]} | {r['seconds_total']:.0f} | {r['slurm_job_id']} |")
    (HERE / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
