#!/usr/bin/env python
"""CFM map sparsity under corruption, CUB vs ImageNet (Ch 6 round 1, Package F, 2026-11-11). CPU.

 Question: does the share of exactly-zero
entries in CFM's direction-A concept maps rise with severity more on CUB than on ImageNet, and does it track L_G
(anchored part sAUC)?

Inputs: <ds>/cfm/maps/{clean,<type>_s<sev>}.pt (direction A: the image's clean top-5 by contribution to the true
class, fixed across conditions; run_maps_cfm.py). Schema per file: maps [n,5,14,14] fp16 and class_map [n,14,14] fp16,
both divided per map by their max |value| (common.maxabs, scale-free), contrib [n,5] = w_{y,k} * a_k with
a_k = (max_p d_{p,k} - mu_k) / sd_k (standardized max-pooled SAE activation), concepts [n,5], y [n], model_dir.

Rules:
  concept map  dense post-threshold SAE activation per patch (>= 0 by construction; no ReLU needed).
    (a) zero share   = fraction of the 196 entries == 0 in the stored fp16 map (= activation exactly 0; fp16 also
                       rounds values below ~6e-8 of the map's peak to 0), mean over (image, concept) pairs.
    (b) all-zero     = fraction of pairs whose 196 entries are all 0.
    (c) mass retained = sum(corrupted map) / sum(clean map) of the same pair, absolute scale, median over pairs with
                       a non-zero clean map. Absolute scale is restored from the stored contribution: the map's peak
                       max_p d_{p,k} = contrib / w_{y,k} * sd_k + mu_k (= the max-pooled activation the head reads;
                       w from W_g.pt of model_dir, no zero weight among the selected pairs), clamped at 0 (fp32
                       round-off of an all-zero map gives ~-6e-8). The scale-free ratio of the normalized sums
                       (`mass_retained_scalefree`) is stored next to it.
  class map    signed head map sum_k w_{y,k}/sd_k d_{p,k} over all 8192 concepts, stored / max |.|.
    (a) zero share after ReLU = fraction of entries <= 0; (b) all-zero = all entries <= 0; (c) mass retained =
    sum relu(corrupted) / sum relu(clean), median over pairs with a positive clean sum. The class map's absolute scale
    is not stored, so (c) is scale-free (each map normalized to max |.| = 1) and reads as a spread ratio, not mass.
  Contrast  LF-CBM (LeGrad) concept maps on CUB: (a) / (b) with the same rule (stored maps are already >= 0).
Severity value = mean over the ten corruptions. L_G part = ch6_loss_summary.json
datasets.<ds>.cfm.sauc_part_anchored.L_G (ImageNet: PartImageNet anchored part sAUC). Spearman rho over the five
severities per dataset (n = 5).

Datasets: cub (1,000), imagenet (1,000-image pool, all 50 cells present), partimagenet (3,477; the population of the
ImageNet L_G part).
Writes cfm_sparsity_summary.{json,md} next to this file (or to --out-dir).

    python experiments/concept_localization/cfm_sparsity.py                       # full
    python experiments/concept_localization/cfm_sparsity.py --cells fog_s3,salt_and_pepper_s5 --out-dir /tmp/x   # smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CORR10 = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog", "random_pixel_dropout", "salt_and_pepper",
          "sparse_random_occlusion", "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
SEVS = (1, 2, 3, 4, 5)
DATASETS = ("cub", "imagenet", "partimagenet")
LG_KEY = {"cub": "cub", "imagenet": "imagenet", "partimagenet": "imagenet"}


def load(p: Path) -> dict:
    return torch.load(str(p), map_location="cpu", mmap=True)


def peaks(d: dict) -> torch.Tensor:
    """[n,5] max-pooled activation of each direction-A concept, recovered from contrib (see docstring)."""
    md = Path(d["model_dir"])
    W = torch.load(md / "W_g.pt").float()
    mu = torch.load(md / "proj_mean.pt").float().reshape(-1)
    sd = torch.load(md / "proj_std.pt").float().reshape(-1)
    c = d["concepts"]
    w = W[d["y"][:, None], c]
    assert bool((w != 0).all()), "zero head weight among selected concepts: peak not recoverable"
    return (d["contrib"].float() / w * sd[c] + mu[c]).clamp_min(0)


def concept_stats(d: dict, pk: torch.Tensor, ref: dict | None) -> dict:
    m = d["maps"].float().flatten(2)                                    # [n,5,196], >= 0, max 1 (or all 0)
    assert float(m.min()) >= 0, "negative entry in a CFM concept map"
    z = m == 0
    s = {"zero_share": float(z.float().mean()), "allzero_share": float(z.all(-1).float().mean()),
         "mean_peak": float(pk.mean())}
    if ref is not None:
        mass, mass_cl = m.sum(-1) * pk, ref["m"].sum(-1) * ref["pk"]
        ok = mass_cl > 0
        s["mass_retained"] = float((mass[ok] / mass_cl[ok]).median())
        s["mass_retained_scalefree"] = float((m.sum(-1)[ok] / ref["m"].sum(-1)[ok]).median())
        s["peak_retained"] = float((pk[ok] / ref["pk"][ok]).median())
        s["n_pairs_mass"] = int(ok.sum())
    return s


def class_stats(d: dict, ref: dict | None) -> dict:
    c = d["class_map"].float().flatten(1).clamp_min(0)                 # ReLU of the signed head map
    z = c == 0
    s = {"zero_share": float(z.float().mean()), "allzero_share": float(z.all(-1).float().mean())}
    if ref is not None:
        cl = ref["c"].sum(-1)
        ok = cl > 0
        s["mass_retained_scalefree"] = float((c.sum(-1)[ok] / cl[ok]).median())
        s["n_pairs_mass"] = int(ok.sum())
    return s


def run_dataset(ds: str, cells: list[str]) -> dict:
    root = HERE / ds / "cfm" / "maps"
    cl = load(root / "clean.pt")
    pk_cl = peaks(cl)
    ref = {"m": cl["maps"].float().flatten(2), "pk": pk_cl, "c": cl["class_map"].float().flatten(1).clamp_min(0)}
    out = {"n_images": len(cl["ids"]), "source": str(root.relative_to(HERE)), "model_dir": cl["model_dir"],
           "clean": {"concept": concept_stats(cl, pk_cl, None), "class": class_stats(cl, None)}, "cells": {}}
    for cell in cells:
        p = root / f"{cell}.pt"
        if not p.exists():
            out.setdefault("missing_cells", []).append(cell); continue
        d = load(p)
        assert list(d["ids"]) == list(cl["ids"]) and torch.equal(d["concepts"], cl["concepts"]), f"order/concepts {p}"
        out["cells"][cell] = {"concept": concept_stats(d, peaks(d), ref), "class": class_stats(d, ref)}
        c = out["cells"][cell]["concept"]
        print(f"[{ds}] {cell} zero {c['zero_share']:.3f} allzero {c['allzero_share']:.3f} "
              f"mass {c['mass_retained']:.3f}", flush=True)
    out["per_severity_mean"] = {}
    for s in SEVS:
        cs = [out["cells"][f"{t}_s{s}"] for t in CORR10 if f"{t}_s{s}" in out["cells"]]
        if len(cs) != len(CORR10):
            continue
        out["per_severity_mean"][str(s)] = {lvl: {k: float(np.mean([c[lvl][k] for c in cs])) for k in cs[0][lvl]}
                                            for lvl in ("concept", "class")}
    return out


def lfcbm_contrast(cells: list[str]) -> dict:
    root = HERE / "cub" / "lfcbm" / "maps"
    st = lambda d: {"zero_share": float((d["maps"].float() <= 0).float().mean()),  # noqa: E731
                    "allzero_share": float((d["maps"].float().flatten(2) <= 0).all(-1).float().mean())}
    out = {"source": str(root.relative_to(HERE)), "rule": "entries <= 0 of the stored LeGrad concept maps (>= 0 by "
           "construction, so == exactly 0)", "clean": st(load(root / "clean.pt")), "cells": {}}
    for cell in cells:
        if (root / f"{cell}.pt").exists():
            out["cells"][cell] = st(load(root / f"{cell}.pt"))
    out["per_severity_mean"] = {}
    for s in SEVS:
        cs = [out["cells"][f"{t}_s{s}"] for t in CORR10 if f"{t}_s{s}" in out["cells"]]
        if len(cs) == len(CORR10):
            out["per_severity_mean"][str(s)] = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
    return out


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=None, help="comma-separated subset (smoke); default all 50")
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args()
    cells = a.cells.split(",") if a.cells else [f"{t}_s{s}" for t in CORR10 for s in SEVS]
    lsum = json.loads((HERE / "ch6_loss_summary.json").read_text())
    res = {"meta": {"written": "2026-11-11", "script": "experiments/concept_localization/cfm_sparsity.py",
                    "rules": "see script docstring", "severity_value": "mean over the ten corruptions"},
           "datasets": {}}
    for ds in DATASETS:
        r = run_dataset(ds, cells)
        an = lsum["datasets"][LG_KEY[ds]]["cfm"]["sauc_part_anchored"]
        r["L_G_part_anchored"] = {"source": an["source"], "clean": an["clean"], "L_G": an["L_G"], "delta": an["delta"]}
        if len(r["per_severity_mean"]) == len(SEVS):
            lg = [an["L_G"][str(s)] for s in SEVS]
            rho = {}
            for lvl, k in (("concept", "zero_share"), ("concept", "allzero_share"), ("concept", "mass_retained"),
                           ("class", "zero_share")):
                v = [r["per_severity_mean"][str(s)][lvl][k] for s in SEVS]
                rho[f"{lvl}.{k}"] = float(spearmanr(v, lg).statistic)
            r["spearman_vs_L_G_part"] = rho
            z0 = r["clean"]["concept"]["zero_share"]
            r["zero_share_rise"] = {str(s): r["per_severity_mean"][str(s)]["concept"]["zero_share"] - z0 for s in SEVS}
            a0 = r["clean"]["concept"]["allzero_share"]
            r["allzero_share_rise"] = {str(s): r["per_severity_mean"][str(s)]["concept"]["allzero_share"] - a0 for s in SEVS}
        res["datasets"][ds] = r
    res["contrast_lfcbm_cub"] = lfcbm_contrast(cells)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cfm_sparsity_summary.json").write_text(json.dumps(res, indent=1))

    L = ["# CFM map sparsity under corruption, CUB vs ImageNet (Package F, 2026-11-11)", "",
         "Written by `cfm_sparsity.py` (rules in its docstring). Direction-A concept maps (clean top-5 by contribution, "
         "fixed across conditions) on the 14x14 grid. Zero share = entries exactly 0 (CFM's thresholded SAE "
         "activation; no ReLU needed). All-zero = pairs with an all-zero map. Mass retained = median over pairs of "
         "sum(corrupted) / sum(clean) at absolute scale (peak restored from `contrib`). Class map: ReLU of the signed "
         "head map; its mass ratio is scale-free. Severity = mean over the ten corruptions. $L_G$ part = anchored part "
         "sAUC, `ch6_loss_summary.json` (ImageNet = PartImageNet).", ""]
    names = {"cub": "CUB (1,000)", "imagenet": "ImageNet (1,000 pool)", "partimagenet": "PartImageNet (3,477)"}
    hdr = ["dataset", "level", "quantity", "clean"] + [f"s{s}" for s in SEVS]
    rows = []
    for ds, r in res["datasets"].items():
        ps = r["per_severity_mean"]
        for lvl, k, lab in (("concept", "zero_share", "zero share"), ("concept", "allzero_share", "all-zero share"),
                            ("concept", "mass_retained", "mass retained (median)"),
                            ("concept", "mass_retained_scalefree", "mass retained, scale-free"),
                            ("concept", "peak_retained", "peak retained (median)"),
                            ("class", "zero_share", "zero share after ReLU"), ("class", "allzero_share", "all-zero share"),
                            ("class", "mass_retained_scalefree", "mass retained, scale-free")):
            cl = r["clean"][lvl].get(k, 1.0 if "retained" in k else None)
            rows.append([names[ds], lvl, lab, f3(cl)] + [f3(ps.get(str(s), {}).get(lvl, {}).get(k)) for s in SEVS])
        lg = r["L_G_part_anchored"]
        rows.append([names[ds], "part", "$L_G$ anchored part sAUC (" + lg["source"].split("/")[0] + ")", "0.000"]
                    + [f3(lg["L_G"][str(s)]) for s in SEVS])
    L += ["## Per severity", "", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    L += ["| " + " | ".join(x) + " |" for x in rows] + [""]
    c = res["contrast_lfcbm_cub"]
    L += ["## Contrast: LF-CBM (LeGrad) concept maps, CUB", "",
          "| quantity | clean | " + " | ".join(f"s{s}" for s in SEVS) + " |", "|---|" + "---|" * (len(SEVS) + 1)]
    for k in ("zero_share", "allzero_share"):
        L.append(f"| {k} | {f3(c['clean'][k])} | " + " | ".join(f3(c["per_severity_mean"].get(str(s), {}).get(k))
                                                               for s in SEVS) + " |")
    L += ["", "## Spearman rho over the five severities vs $L_G$ part", "", "| dataset | " +
          " | ".join(["concept zero share", "concept all-zero share", "concept mass retained", "class zero share"]) + " |",
          "|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        rho = r.get("spearman_vs_L_G_part", {})
        L.append(f"| {names[ds]} | " + " | ".join(f3(rho.get(k)) for k in
                 ("concept.zero_share", "concept.allzero_share", "concept.mass_retained", "class.zero_share")) + " |")
    L += ["", "## Rise of the concept zero share over clean (points)", "",
          "| dataset | " + " | ".join(f"s{s}" for s in SEVS) + " |", "|---|" + "---|" * len(SEVS)]
    for ds, r in res["datasets"].items():
        if "zero_share_rise" in r:
            L.append(f"| {names[ds]} | " + " | ".join(f3(r["zero_share_rise"][str(s)]) for s in SEVS) + " |")
    (out / "cfm_sparsity_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
