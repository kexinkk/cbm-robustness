#!/usr/bin/env python
"""grounding_summary.md: object metrics vs the SAM2 pseudo-lesion mask (added 2026-10-30). CPU, seconds.
Reads experiments/concept_localization/<ds>/<fam>/localization.json (compute_metrics output)."""
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CL = HERE.parents[1] / "experiments" / "concept_localization"
FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
MET = [("class_iou", "IoU"), ("class_prec_iou", "prec-IoU"), ("class_dice", "Dice"), ("class_top20_in_obj", "top-20 % in")]


def fmt(v):
    return "–" if v is None else f"{v:.3f}"


def main() -> None:
    out = ["# Grounding vs SAM2 pseudo-lesion mask (skin_lesion_grounding, 2026-10-30)", "",
           "Class map (LeGrad / head-on-maps) vs the pseudo-lesion mask; sev 3 / 5 = mean over the 10 corruptions. "
           "Concept-map IoU = mean over the 5 concept maps. Bars = dataset prior (mean pseudo-lesion mask) and centred "
           "Gaussian (sigma 56 px), same metrics, no corruption. The reference is a pseudo-lesion mask, not ground truth.", ""]
    sauc_seen = False
    for ds in ["skincon", "derm7pt"]:
        gt = torch.load(CL / ds / "gt.pt")
        ok = gt["obj_mask"].flatten(1).any(1)
        out += [f"## {ds}: {int(ok.sum())}/{len(ok)} kept ({ok.float().mean():.1%})", ""]
        hdr = "| model | cond | " + " | ".join(n for _, n in MET) + " | concept IoU |"
        rows = [hdr, "|" + "---|" * (len(MET) + 3)]
        extra = []
        for fam in FAMS:
            p = CL / ds / fam / "localization.json"
            if not p.exists():
                rows.append(f"| {fam} | missing | " + " | ".join("–" for _ in MET) + " | – |")
                continue
            d = json.loads(p.read_text())
            if "class_iou" not in d["clean"]:
                rows.append(f"| {fam} | no gt in json | " + " | ".join("–" for _ in MET) + " | – |")
                continue
            sk = [k for k in d["clean"] if "sauc" in k.lower()]
            if sk:
                sauc_seen = True
                extra.append(f"- {fam}: " + ", ".join(f"{k} clean {fmt(d['clean'][k])} / s3 {fmt(d['per_severity_mean']['3'].get(k))}"
                                                     f" / s5 {fmt(d['per_severity_mean']['5'].get(k))}" for k in sk))
            for cond, c in (("clean", d["clean"]), ("sev 3", d["per_severity_mean"]["3"]), ("sev 5", d["per_severity_mean"]["5"])):
                rows.append(f"| {fam} | {cond} | " + " | ".join(fmt(c.get(k)) for k, _ in MET) + f" | {fmt(c.get('concept_iou'))} |")
        b = json.loads((CL / ds / "dcbm" / "localization.json").read_text()).get("baselines", {})
        for nm in ("prior", "centre"):
            rows.append(f"| bar: {nm} | – | " + " | ".join(fmt(b.get(f"{nm}_{k[6:]}")) for k, _ in MET) + " | – |")
        out += rows + [""] + (["sAUC:"] + extra + [""] if extra else [])
    if not sauc_seen:
        out += ["sAUC: not present in localization.json (compute_metrics extension had not landed when this ran).", ""]
    out += ["## Reading", "", "_(filled after inspection)_", ""]
    (HERE / "grounding_summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
