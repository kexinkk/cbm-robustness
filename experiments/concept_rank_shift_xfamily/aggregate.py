#!/usr/bin/env python
"""Aggregate six-family stage-2 rank metrics into summary.md + summary.json (2026-10-30).

One table per dataset: rows = families, columns = sev-3 / sev-5 argmax-shift, top-5 Jaccard and
Spearman rho in standardized (`std`, what the head reads) and raw (scaler input) space, plus
accuracy and encoder cosine. Sanity line: DCBM `raw` per-cell metrics vs the DCBM-only
`experiments/<ds>_c_propagation/summary.json` (different clean-embedding path, so close but
not identical); reports the max absolute difference over shared cells.

    python experiments/concept_rank_shift_xfamily/aggregate.py [datasets...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
METRICS = [("argmax_shift_fraction", "argmax"), ("top5_jaccard_mean", "J@5"), ("spearman_rho_mean", "rho")]
SEVS = ["3", "5"]


def fmt(v, nd=3):
    return "–" if v is None else f"{v:.{nd}f}"


def sanity(ds: str, res: dict) -> dict | None:
    p = REPO / f"experiments/{ds}_c_propagation/summary.json"
    if "dcbm" not in res or not p.exists():
        return None
    ref = json.loads(p.read_text())["metrics"]["by_cell"]
    cells = res["dcbm"]["cells"]
    diffs = {m: 0.0 for m, _ in METRICS}
    n = 0
    for key, r in ref.items():
        _, corr, sev = key.split("|")
        c = cells.get(f"{corr}_s{sev}")
        if c is None:
            continue
        n += 1
        for m, _ in METRICS:
            diffs[m] = max(diffs[m], abs(c["raw"][m] - r[m]))
    return {"n_shared_cells": n, "max_abs_diff": diffs}


def main() -> None:
    dss = sys.argv[1:] or [d for d in CFG["families"] if (HERE / d).is_dir()]
    out, md = {}, ["# Stage-2 rank metrics, six families (deployed models, combined corruption set)", "",
                   "Per-severity means over corruption types. `std` = standardized activations the head reads; "
                   "`raw` = scaler input (DCBM softmax scores, other families projections). "
                   "Encoder cosine only for families whose cached feature is the CLIP z.", ""]
    for ds in dss:
        res = {}
        for fam in CFG["families"][ds]:
            f = HERE / ds / f"{fam}.json"
            if f.exists():
                res[fam] = json.loads(f.read_text())
        missing = [f for f in CFG["families"][ds] if f not in res]
        rows = {}
        for fam, d in res.items():
            bs = d["by_severity"]
            row = {"K": d.get("K"), "clean_acc": d["cells"].get("clean", {}).get("acc")}
            for s in SEVS:
                b = bs.get(s) or bs.get(int(s)) or {}
                row[f"acc_s{s}"] = b.get("acc")
                row[f"enc_cos_s{s}"] = b.get("encoder_cosine_mean")
                for space in ("std", "raw"):
                    for m, _ in METRICS:
                        row[f"{space}_{m}_s{s}"] = (b.get(space) or {}).get(m)
            rows[fam] = row
        san = sanity(ds, res)
        out[ds] = {"families": rows, "missing": missing, "sanity_dcbm_raw_vs_c_propagation": san}

        md += [f"## {ds}" + (f" (missing: {', '.join(missing)})" if missing else ""), ""]
        for space in ("std", "raw"):
            hdr = ["family", "K"] + [f"{lab} s{s}" for s in SEVS for _, lab in METRICS]
            md += [f"**{space} space**", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            for fam, r in rows.items():
                cells = [fam, str(r["K"])] + [fmt(r[f"{space}_{m}_s{s}"]) for s in SEVS for m, _ in METRICS]
                md.append("| " + " | ".join(cells) + " |")
            md.append("")
        hdr = ["family", "clean acc", "acc s3", "acc s5", "enc cos s3", "enc cos s5"]
        md += ["**accuracy / encoder cosine**", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for fam, r in rows.items():
            md.append("| " + " | ".join([fam, fmt(r["clean_acc"]), fmt(r["acc_s3"]), fmt(r["acc_s5"]),
                                          fmt(r["enc_cos_s3"]), fmt(r["enc_cos_s5"])]) + " |")
        md.append("")
        if san:
            dd = san["max_abs_diff"]
            md += [f"Sanity (DCBM raw vs `{ds}_c_propagation`, {san['n_shared_cells']} shared cells): max |Δ| "
                   + ", ".join(f"{lab} {dd[m]:.4f}" for m, lab in METRICS), ""]
        else:
            md += ["Sanity: no `_c_propagation` reference or no DCBM result.", ""]
    (HERE / "summary.json").write_text(json.dumps(out, indent=2))
    (HERE / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
