#!/usr/bin/env python
"""Encoder shift as paired cosine on four datasets and both encoders (thesis T4.1, added 2026-11-04). CPU.

Same definitions as experiments/cub_encoder_cone_control/run.py (E15), extended to ImageNet, CUB, SkinCon,
Derm7pt and to the LAION encoder:
  encoders   openai = CLIP ViT-B/16 (OpenAI weights), Family(ds, "dcbm"): encoder of DCBM / LF-CBM / PCBM /
                      SALF-CBM / SL-CBM (SL-CBM's and SALF-CBM's Family features are concept-level, slcbm_h /
                      salf_c, not a third encoder embedding);
             laion  = OpenCLIP ViT-B/16 (LAION-2B), Family(ds, "laion_lp") (laion_z): the encoder of CFM.
  (a) paired cosine cos(z_i, z~_i) of the L2-normalized clean and corrupted embedding of the same test image;
      per cell mean (+ p05/p50/p95), per severity = mean over the ten corruptions (+ min / max cell)
  (b) same-class reference = mean cosine over ALL pairs of distinct clean test images of the same class;
      different-class reference = mean over ALL pairs of different classes. Computed EXACTLY on every dataset
      with the closed form via class sums (sum_c |S_c|^2 etc.), so no pair sampling is needed on ImageNet.
  (c) share of images whose paired cosine exceeds the same-class reference (global), and exceeds the image's
      own same-class reference (mean cos to the other clean images of its class).

    python experiments/encoder_cosine_xdataset/run.py [--ds imagenet cub ...] [--enc openai laion]
Per (ds, enc) results/<ds>_<enc>.json (skip-if-exists); summary.{json,md} aggregated at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402

DATASETS = ["imagenet", "cub", "skincon", "derm7pt"]
ENCODERS = {"openai": ("dcbm", "CLIP ViT-B/16 (OpenAI)"), "laion": ("laion_lp", "OpenCLIP ViT-B/16 (LAION-2B)")}
SEVS = [1, 2, 3, 4, 5]


def class_refs(z: torch.Tensor, y: torch.Tensor):
    """Exact same-/different-class mean cosine over all distinct pairs + per-image own-class reference."""
    C = int(y.max()) + 1
    S = torch.zeros(C, z.shape[1], dtype=z.dtype).index_add_(0, y, z)        # class sums
    n = torch.bincount(y, minlength=C).double()
    sq = (z * z).sum(1)                                                       # = 1 after normalization
    same_num = float((S * S).sum() - sq.sum())
    same_den = float((n * (n - 1)).sum())
    tot = z.sum(0)
    all_num = float(tot @ tot - sq.sum())
    all_den = float(len(z) * (len(z) - 1))
    diff_ref = (all_num - same_num) / (all_den - same_den)
    own = ((z * S[y]).sum(1) - sq) / (n[y] - 1).clamp(min=1)                  # mean cos to the other images of its class
    return same_num / same_den, diff_ref, own, n


def run_one(ds: str, enc: str) -> dict:
    out_p = HERE / "results" / f"{ds}_{enc}.json"
    if out_p.exists():
        print(f"[skip] {out_p} exists", flush=True)
        return json.loads(out_p.read_text())
    t0 = time.time()
    F = Family(ds, ENCODERS[enc][0])
    ids, z, y = F.clean("test")
    z = torch.nn.functional.normalize(z.double(), dim=1)
    y = torch.as_tensor(y).long()
    same_ref, diff_ref, own, n_c = class_refs(z, y)
    row = {i: r for r, i in enumerate(ids)}
    q = lambda v: [float(x) for x in torch.quantile(v.float(), torch.tensor([0.05, 0.5, 0.95]))]
    cells, per_sev = {}, {}
    for corr in resolve_corruptions("combined"):
        for s in SEVS:
            cid, cz = F.test_cell(corr, s)
            assert len(cid) == len(ids) and set(cid) == set(row), f"{ds}/{enc} {corr}_s{s}: id mismatch"
            order = torch.tensor([row[i] for i in cid])
            zc = torch.zeros_like(z)
            zc[order] = torch.nn.functional.normalize(cz.double(), dim=1)
            pc = (z * zc).sum(1)
            c = {"paired_cos": float(pc.mean()), "paired_cos_p05_p50_p95": q(pc),
                 "frac_above_same_ref": float((pc > same_ref).double().mean()),
                 "frac_above_own_same_ref": float((pc > own).double().mean()),
                 "frac_below_diff_ref": float((pc < diff_ref).double().mean())}
            cells[f"{corr}_s{s}"] = c
            per_sev.setdefault(s, []).append(c)
            print(f"{ds:9s} {enc:6s} {corr:26s} s{s}: paired {c['paired_cos']:.3f}  >same {c['frac_above_same_ref']:.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
            del cz, zc
    keys = ("paired_cos", "frac_above_same_ref", "frac_above_own_same_ref", "frac_below_diff_ref")
    sev = {str(s): {k: float(np.mean([c[k] for c in v])) for k in keys}
           | {"paired_cos_min_cell": float(min(c["paired_cos"] for c in v)),
              "paired_cos_max_cell": float(max(c["paired_cos"] for c in v))} for s, v in per_sev.items()}
    out = {"dataset": ds, "encoder": enc, "encoder_name": ENCODERS[enc][1], "family_loader": ENCODERS[enc][0],
           "n_test": len(ids), "n_classes": int((n_c > 0).sum()), "n_same_pairs": int((n_c * (n_c - 1)).sum()) // 2,
           "same_class_ref": same_ref, "diff_class_ref": diff_ref, "refs_exact_all_pairs": True,
           "own_same_ref_p05_p50_p95": q(own), "per_severity": sev, "cells": cells,
           "runtime_s": time.time() - t0}
    out_p.write_text(json.dumps(out, indent=1))
    return out


def summarize(res: dict) -> None:
    corrs = resolve_corruptions("combined")
    meta = {"git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "date": time.strftime("%Y-%m-%d")}
    summ = {"meta": meta, "definitions": __doc__, "rows": {}}
    L = ["# Encoder shift as paired cosine, four datasets x two encoders (T4.1, 2026-11-04)", "",
         "Paired cos = cos(clean, corrupted) of the same test image, L2-normalized encoder embedding, mean over images, "
         "then over the ten corruptions. Same-class / different-class ref = mean cos over ALL pairs of distinct clean test "
         "images of the same / of different classes (exact, closed form). Above = share of images with paired cos > same-class ref "
         "(mean over corruptions). Full test sets.", "",
         "| dataset | encoder | n | paired s1 | s2 | s3 | s4 | s5 | s3 cell range | s5 cell range | same-class ref | diff-class ref | above same s1 | s3 | s5 | above own-class s3 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for (ds, enc), r in res.items():
        ps = r["per_severity"]
        summ["rows"][f"{ds}/{enc}"] = {k: r[k] for k in ("dataset", "encoder", "encoder_name", "n_test", "n_classes",
                                                       "same_class_ref", "diff_class_ref")} | {"per_severity": ps}
        L.append(f"| {ds} | {enc} | {r['n_test']} | " + " | ".join(f"{ps[str(s)]['paired_cos']:.3f}" for s in SEVS)
                 + f" | {ps['3']['paired_cos_min_cell']:.2f}–{ps['3']['paired_cos_max_cell']:.2f}"
                 + f" | {ps['5']['paired_cos_min_cell']:.2f}–{ps['5']['paired_cos_max_cell']:.2f}"
                 + f" | {r['same_class_ref']:.3f} | {r['diff_class_ref']:.3f} | "
                 + " | ".join(f"{ps[str(s)]['frac_above_same_ref']:.3f}" for s in (1, 3, 5))
                 + f" | {ps['3']['frac_above_own_same_ref']:.3f} |")
    L += ["", "## Per cell (paired cos)", ""]
    for (ds, enc), r in res.items():
        L += [f"### {ds} / {enc}", "", "| corruption | " + " | ".join(f"s{s}" for s in SEVS) + " |", "|---|" + "---:|" * 5]
        for c in corrs:
            L.append(f"| {c} | " + " | ".join(f"{r['cells'][f'{c}_s{s}']['paired_cos']:.3f}" for s in SEVS) + " |")
        L.append("")
    summ["cells"] = {f"{ds}/{enc}": {k: v["paired_cos"] for k, v in r["cells"].items()} for (ds, enc), r in res.items()}
    (HERE / "summary.json").write_text(json.dumps(summ, indent=1))
    (HERE / "summary.md").write_text("\n".join(L) + "\n")
    print((HERE / "summary.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=DATASETS)
    ap.add_argument("--enc", nargs="+", default=list(ENCODERS))
    a = ap.parse_args()
    for ds in a.ds:
        for enc in a.enc:
            run_one(ds, enc)
    res = {}
    for ds in DATASETS:                                  # aggregate whatever is on disk, canonical order
        for enc in ENCODERS:
            p = HERE / "results" / f"{ds}_{enc}.json"
            if p.exists():
                res[(ds, enc)] = json.loads(p.read_text())
    summarize(res)


if __name__ == "__main__":
    main()
